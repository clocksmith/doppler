// inkling_conv_history_update.wgsl

// Updates one slot slice of a packed [stateSlotCount, historyLen, width] conv history buffer.
// One thread per channel shifts existing history left and appends the newest tokens from input.

override WORKGROUP_SIZE: u32 = 256u;

struct Uniforms {
    num_tokens: u32,
    width: u32,
    history_len: u32,
    slot_offset: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> history: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let channel = gid.x;
    if (channel >= u.width) {
        return;
    }
    let hist_len = u.history_len;
    let n_tok = u.num_tokens;

    if (n_tok >= hist_len) {
        let start_tok = n_tok - hist_len;
        for (var j: u32 = 0u; j < hist_len; j = j + 1u) {
            history[u.slot_offset + j * u.width + channel] = input[(start_tok + j) * u.width + channel];
        }
    } else {
        let keep = hist_len - n_tok;
        for (var j: u32 = 0u; j < keep; j = j + 1u) {
            history[u.slot_offset + j * u.width + channel] = history[u.slot_offset + (j + n_tok) * u.width + channel];
        }
        for (var j: u32 = 0u; j < n_tok; j = j + 1u) {
            history[u.slot_offset + (keep + j) * u.width + channel] = input[j * u.width + channel];
        }
    }
}
