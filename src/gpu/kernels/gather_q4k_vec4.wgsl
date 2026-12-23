// Token embedding lookup from row-packed Q4_K rows -> F32.
// A block holds 256 values: d, dmin, 6-bit scales and mins for 8 groups of 32,
// then 4-bit values. value = d * scale * q - dmin * min.

override WORKGROUP_SIZE_VEC4: u32 = 64u;

struct Uniforms {
    num_tokens: u32,
    hidden_size: u32,
    vocab_size: u32,
    transpose: u32,
    index_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> embeddings: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;

const BLOCK_WORDS: u32 = 36u;

// Scales and mins of groups 0-3 take the low 6 bits of a byte; groups 4-7 keep
// their low 4 bits in the third word and their high 2 bits beside groups 0-3.
fn group_scale_min(block: u32, group: u32) -> vec2<f32> {
    let shift = (group & 3u) * 8u;
    let low = vec2<u32>(embeddings[block + 1u], embeddings[block + 2u]) >> vec2<u32>(shift);
    if (group < 4u) {
        return vec2<f32>(low & vec2<u32>(63u));
    }
    let high = embeddings[block + 3u] >> shift;
    return vec2<f32>((vec2<u32>(high, high >> 4u) & vec2<u32>(15u)) | ((low >> vec2<u32>(2u)) & vec2<u32>(48u)));
}

@compute @workgroup_size(WORKGROUP_SIZE_VEC4, 1, 1)
fn gather_q4k_vec4(@builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) group_count: vec3<u32>) {
    let tid = gid.x + gid.y * group_count.x * WORKGROUP_SIZE_VEC4;
    let vec4_per_row = u.hidden_size / 4u;
    if (tid >= u.num_tokens * vec4_per_row) {
        return;
    }
    let token_id = indices[tid / vec4_per_row + u.index_offset];
    if (token_id >= u.vocab_size) {
        output[tid] = vec4<f32>(0.0);
        return;
    }

    let dim = (tid % vec4_per_row) * 4u;
    let block = (token_id * (u.hidden_size / 256u) + dim / 256u) * BLOCK_WORDS;
    let group = (dim % 256u) / 32u;
    // Even groups take the low half of each byte, odd groups the high half.
    let word = embeddings[block + 4u + (group / 2u) * 8u + (dim % 32u) / 4u] >> ((group & 1u) * 4u);
    let q = vec4<f32>((vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u));
    let factors = unpack2x16float(embeddings[block]) * group_scale_min(block, group);
    output[tid] = factors.x * q - vec4<f32>(factors.y);
}
