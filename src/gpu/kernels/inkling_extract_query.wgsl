// inkling_extract_query.wgsl

// Extracts one query slice [num_tokens, hidden_size] from [num_tokens, num_queries, hidden_size].

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    num_queries: u32,
    query_idx: u32,
    hidden_size: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u.num_tokens * u.hidden_size;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let token_idx = idx / u.hidden_size;
    let col = idx % u.hidden_size;
    let src_idx = (token_idx * u.num_queries + u.query_idx) * u.hidden_size + col;
    dst[idx] = src[src_idx];
}
