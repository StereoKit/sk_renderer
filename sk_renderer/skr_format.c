// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2026 Nick Klingensmith
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.

// Texture format and mip math, the same for every backend

#include "_skr_shared.h"

void skr_tex_fmt_block_info(skr_tex_fmt_ format, uint32_t* opt_out_block_width, uint32_t* opt_out_block_height, uint32_t* opt_out_bytes_per_block) {
	uint32_t block_w = 1, block_h = 1, block_bytes = 0;

	switch (format) {
		// BC formats (4x4 blocks)
		case skr_tex_fmt_bc1_rgb:
		case skr_tex_fmt_bc1_rgb_srgb:
		case skr_tex_fmt_bc1_rgba:
		case skr_tex_fmt_bc1_rgba_srgb:
		case skr_tex_fmt_bc4_r:
		case skr_tex_fmt_bc4_rsn:
			block_w = 4; block_h = 4; block_bytes = 8; break;
		case skr_tex_fmt_bc2_rgba:
		case skr_tex_fmt_bc2_rgba_srgb:
		case skr_tex_fmt_bc3_rgba:
		case skr_tex_fmt_bc3_rgba_srgb:
		case skr_tex_fmt_bc5_rg:
		case skr_tex_fmt_bc5_rgsn:
		case skr_tex_fmt_bc6h_rgbuf:
		case skr_tex_fmt_bc6h_rgbf:
		case skr_tex_fmt_bc7_rgba:
		case skr_tex_fmt_bc7_rgba_srgb:
			block_w = 4; block_h = 4; block_bytes = 16; break;

		// ATC formats (4x4 blocks)
		case skr_tex_fmt_atc_rgb:
			block_w = 4; block_h = 4; block_bytes = 8; break;
		case skr_tex_fmt_atc_rgba:
			block_w = 4; block_h = 4; block_bytes = 16; break;

		// ETC formats (4x4 blocks)
		case skr_tex_fmt_etc1_rgb:
		case skr_tex_fmt_etc1_rgb_srgb:
			block_w = 4; block_h = 4; block_bytes = 8; break;
		case skr_tex_fmt_etc2_rgba:
		case skr_tex_fmt_etc2_rgba_srgb:
			block_w = 4; block_h = 4; block_bytes = 16; break;
		case skr_tex_fmt_etc2_r11:
			block_w = 4; block_h = 4; block_bytes = 8; break;
		case skr_tex_fmt_etc2_rg11:
			block_w = 4; block_h = 4; block_bytes = 16; break;

		// PVRTC formats (variable block sizes, but typically 4x4 for 4bpp)
		case skr_tex_fmt_pvrtc1_rgb:
		case skr_tex_fmt_pvrtc1_rgb_srgb:
			block_w = 8; block_h = 4; block_bytes = 8; break; // 2bpp
		case skr_tex_fmt_pvrtc1_rgba:
		case skr_tex_fmt_pvrtc1_rgba_srgb:
		case skr_tex_fmt_pvrtc2_rgba:
		case skr_tex_fmt_pvrtc2_rgba_srgb:
			block_w = 4; block_h = 4; block_bytes = 8; break; // 4bpp

		// ASTC 4x4 (16 bytes per block)
		case skr_tex_fmt_astc4x4_rgba:
		case skr_tex_fmt_astc4x4_rgba_srgb:
			block_w = 4; block_h = 4; block_bytes = 16; break;

		// ASTC 6x6 (16 bytes per block)
		case skr_tex_fmt_astc6x6_rgba:
		case skr_tex_fmt_astc6x6_rgba_srgb:
			block_w = 6; block_h = 6; block_bytes = 16; break;

		// ASTC 8x8 HDR (16 bytes per block)
		case skr_tex_fmt_astc8x8_rgba_hdr:
			block_w = 8; block_h = 8; block_bytes = 16; break;

		// Uncompressed formats (1x1 "blocks")
		case skr_tex_fmt_r8:
		case skr_tex_fmt_r8sn:
		case skr_tex_fmt_r8ui:
		case skr_tex_fmt_r8si:
		case skr_tex_fmt_r8_srgb:       block_bytes = 1;  break;
		case skr_tex_fmt_r8g8:
		case skr_tex_fmt_r16:
		case skr_tex_fmt_r16sn:
		case skr_tex_fmt_r16ui:
		case skr_tex_fmt_r16si:
		case skr_tex_fmt_r16f:
		case skr_tex_fmt_depth16:       block_bytes = 2;  break;
		case skr_tex_fmt_depth16s8:     block_bytes = 3;  break;
		case skr_tex_fmt_rgba32_srgb:
		case skr_tex_fmt_rgba32:
		case skr_tex_fmt_bgra32_srgb:
		case skr_tex_fmt_bgra32:
		case skr_tex_fmt_rg11b10uf:
		case skr_tex_fmt_rgb10a2:
		case skr_tex_fmt_r32ui:
		case skr_tex_fmt_r32si:
		case skr_tex_fmt_r32f:
		case skr_tex_fmt_depth32:
		case skr_tex_fmt_depth24s8:
		case skr_tex_fmt_rgb9e5uf:      block_bytes = 4;  break;
		case skr_tex_fmt_depth32s8:     block_bytes = 5;  break;
		case skr_tex_fmt_rgba64un:
		case skr_tex_fmt_rgba64sn:
		case skr_tex_fmt_rgba64ui:
		case skr_tex_fmt_rgba64si:
		case skr_tex_fmt_rgba64f:       block_bytes = 8;  break;
		case skr_tex_fmt_rgba128f:      block_bytes = 16; break;

		// YUV 4:2:0 has no real block; a 2x2 texel region's total multi-plane byte
		// footprint keeps size math correct (uploads still need the YUV path).
		case skr_tex_fmt_nv12:
		case skr_tex_fmt_yuv420p:       block_w = 2; block_h = 2; block_bytes = 6;  break;
		case skr_tex_fmt_p010:          block_w = 2; block_h = 2; block_bytes = 12; break;

		default:                        block_bytes = 0;  break;
	}

	if (opt_out_block_width)      *opt_out_block_width      = block_w;
	if (opt_out_block_height)     *opt_out_block_height     = block_h;
	if (opt_out_bytes_per_block)  *opt_out_bytes_per_block  = block_bytes;
}

uint32_t skr_tex_calc_mip_count(skr_vec3i_t size) {
	int32_t max_dim = size.x > size.y ? size.x : size.y;
	if (size.z > max_dim) max_dim = size.z;
	if (max_dim < 1) return 0;

	uint32_t count = 1;
	while (max_dim > 1) {
		max_dim >>= 1;
		count++;
	}
	return count;
}

skr_vec3i_t skr_tex_calc_mip_dimensions(skr_vec3i_t base_size, uint32_t mip_level) {
	skr_vec3i_t result = {
		.x = base_size.x >> mip_level,
		.y = base_size.y >> mip_level,
		.z = base_size.z >> mip_level,
	};
	if (result.x < 1) result.x = 1;
	if (result.y < 1) result.y = 1;
	if (result.z < 1) result.z = 1;
	return result;
}

uint64_t skr_tex_calc_mip_size(skr_tex_fmt_ format, skr_vec3i_t base_size, uint32_t mip_level) {
	skr_vec3i_t mip_size = skr_tex_calc_mip_dimensions(base_size, mip_level);

	uint32_t block_w, block_h, block_bytes;
	skr_tex_fmt_block_info(format, &block_w, &block_h, &block_bytes);
	if (block_w == 0 || block_h == 0) return 0;

	uint64_t blocks_x = (mip_size.x + block_w - 1) / block_w;
	uint64_t blocks_y = (mip_size.y + block_h - 1) / block_h;

	return blocks_x * blocks_y * mip_size.z * block_bytes;
}
