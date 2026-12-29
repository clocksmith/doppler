// Matrix Multiplication Kernel - packed BF16 weights, f32 activations
//
// A is f32 (activations), B is packed BF16 (weights), C is f32.
// C[M,N] = A[M,K] * B[K,N]  (or B^T when transpose_b=1)
// BF16 values are retained exactly from source checkpoint storage and expanded
// to f32 at the point of use. Two BF16 values occupy each u32 storage element.

const MAX_TILE_SIZE: u32 = 16u;
const TILE_STRIDE: u32 = MAX_TILE_SIZE + 1u;
const TILE_AREA: u32 = MAX_TILE_SIZE * TILE_STRIDE;

override TILE_SIZE: u32 = 16u;  // Must be <= MAX_TILE_SIZE

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    transpose_b: u32,  // 0 = normal, 1 = B is stored transposed [N,K]
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> tileA: array<f32, TILE_AREA>;
// Keep workgroup storage in f32 for broader Vulkan/Dawn compatibility on mobile.
var<workgroup> tileB: array<f32, TILE_AREA>;

fn load_bf16(index: u32) -> f32 {
    let packed = B[index >> 1u];
    let bits = select(packed & 0xffffu, packed >> 16u, (index & 1u) == 1u);
    return bitcast<f32>(bits << 16u);
}

@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    if (TILE_SIZE > MAX_TILE_SIZE) {
        return;
    }

    let local_col = lid.x;
    let local_row = lid.y;
    let row = wid.x * TILE_SIZE + local_row;
    let col = wid.y * TILE_SIZE + local_col;

    var sum: f32 = 0.0;

    let num_tiles = (u.K + TILE_SIZE - 1u) / TILE_SIZE;
    let tile_idx = local_row * TILE_STRIDE + local_col;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE_SIZE + local_col;

        if (row < u.M && a_col < u.K) {
            tileA[tile_idx] = A[row * u.K + a_col];
        } else {
            tileA[tile_idx] = 0.0;
        }

        if (u.transpose_b == 0u) {
            let b_row = t * TILE_SIZE + local_row;
            if (b_row < u.K && col < u.N) {
                tileB[tile_idx] = load_bf16(b_row * u.N + col);
            } else {
                tileB[tile_idx] = 0.0;
            }
        } else {
            // B is [N, K]; coalesce across K using local_col and transpose into padded tileB.
            let b_col = wid.y * TILE_SIZE + local_row;
            let b_k = a_col;
            if (b_k < u.K && b_col < u.N) {
                tileB[local_col * TILE_STRIDE + local_row] = load_bf16(b_col * u.K + b_k);
            } else {
                tileB[local_col * TILE_STRIDE + local_row] = 0.0;
            }
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < TILE_SIZE; k = k + 1u) {
            let a_val = tileA[local_row * TILE_STRIDE + k];
            let b_val = tileB[k * TILE_STRIDE + local_col];
            sum = sum + a_val * b_val;
        }

        workgroupBarrier();
    }

    if (row < u.M && col < u.N) {
        C[row * u.N + col] = sum * u.alpha;
    }
}
