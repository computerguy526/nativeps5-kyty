// Conformance test shaders (hand-written RDNA2, GFX10.1; gen_shaders.py assembles them into conf_shaders.h).
// Register conventions (Kyty's front end): CS user SGPRs s0.., then the group ids; thread ids v0..v2.
// VS user SGPRs s8.., vertex index v5, instance index v8. PS user SGPRs s0.., persp-centre I/J v0/v1.

//@ cs_fill   s[0:3] V# stride 4, s4 value, s5 group id (64 threads): dst[i] = value + i
	s_lshl_b32 s6, s5, 6
	v_add_nc_u32_e32 v1, s6, v0
	v_add_nc_u32_e32 v2, s4, v1
	buffer_store_dword v2, v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_copy   s[0:3] V# src, s[4:7] V# dst (stride 4), s8 xor value, s9 group id: dst[i] = src[i] ^ value
	s_lshl_b32 s10, s9, 6
	v_add_nc_u32_e32 v1, s10, v0
	buffer_load_dword v2, v1, s[0:3], 0 idxen
	v_xor_b32_e32 v2, s8, v2
	buffer_store_dword v2, v1, s[4:7], 0 idxen
	s_endpgm

//@ cs_image_to_buffer   s[0:7] T#, s[8:11] V# dst (stride 16), s12 width, s13/s14 group id (8x8): dst[y*w+x] = rgba32f
	s_lshl_b32 s13, s13, 3
	s_lshl_b32 s14, s14, 3
	v_add_nc_u32_e32 v0, s13, v0
	v_add_nc_u32_e32 v1, s14, v1
	image_load v[2:5], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	v_mul_lo_u32 v6, v1, s12
	v_add_nc_u32_e32 v6, v6, v0
	buffer_store_dwordx4 v[2:5], v6, s[8:11], 0 idxen
	s_endpgm

//@ cs_image_fill   s[0:7] T# (storage), s[8:11] colour, s12/s13 group id (8x8)
	s_lshl_b32 s12, s12, 3
	s_lshl_b32 s13, s13, 3
	v_add_nc_u32_e32 v0, s12, v0
	v_add_nc_u32_e32 v1, s13, v1
	v_mov_b32_e32 v2, s8
	v_mov_b32_e32 v3, s9
	v_mov_b32_e32 v4, s10
	v_mov_b32_e32 v5, s11
	image_store v[2:5], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ vs_pull   s[8:11] V# stride 32 {pos xyzw, attr xyzw}, s12 x step per instance
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[12:15], v5, s[8:11], 0 idxen offset:16
	v_cvt_f32_u32_e32 v9, v8
	v_mul_f32_e32 v9, s12, v9
	v_add_f32_e32 v0, v0, v9
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ vs_plants   s[8:11] V# as vs_pull's, s[12:15] V# of 64 bytes an instance: a matrix (its first number the scale, its last row to add); s[16:19] V#: x to add
	s_buffer_load_dword s20, s[16:19], 0x0
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[12:15], v5, s[8:11], 0 idxen offset:16
	v_lshlrev_b32_e32 v9, 2, v8
	buffer_load_format_xyzw v[20:23], v9, s[12:15], 0 idxen
	v_add_nc_u32_e32 v9, 3, v9
	buffer_load_format_xyzw v[16:19], v9, s[12:15], 0 idxen
	v_mad_f32 v0, v0, v20, v16
	v_add_f32_e32 v0, s20, v0
	v_mad_f32 v1, v1, v20, v17
	v_add_f32_e32 v2, v2, v18
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ vs_wind   vs_pull's V#, s[12:15] V# constants: x * the count at byte 92, + y * the factor at byte 100 (a plant's bend)
	s_buffer_load_dword s16, s[12:15], 0x5c
	s_buffer_load_dword s17, s[12:15], 0x64
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[12:15], v5, s[8:11], 0 idxen offset:16
	v_cvt_f32_i32_e32 v9, s16
	v_mul_f32_e32 v10, s17, v1
	v_mul_f32_e32 v0, v0, v9
	v_add_f32_e32 v0, v0, v10
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ vs_wind_other   the same, another program
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	s_buffer_load_dword s16, s[12:15], 0x5c
	s_buffer_load_dword s17, s[12:15], 0x64
	buffer_load_format_xyzw v[12:15], v5, s[8:11], 0 idxen offset:16
	v_cvt_f32_i32_e32 v9, s16
	v_mul_f32_e32 v10, s17, v1
	v_mul_f32_e32 v0, v0, v9
	v_add_f32_e32 v0, v0, v10
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ vs_fetch   s[8:15] T#: the position of vertex i is the texel (i, 0)
	v_mov_b32_e32 v6, 0
	image_load v[0:3], v[5:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	exp pos0 v0, v1, v2, v3 done
	exp param0 v0, v1, v2, v3
	s_endpgm

//@ vs_full   full-screen triangle from the vertex index, s8 = depth: attr = uv
	v_and_b32_e32 v0, 1, v5
	v_and_b32_e32 v1, 2, v5
	v_cvt_f32_u32_e32 v0, v0
	v_cvt_f32_u32_e32 v1, v1
	v_mul_f32_e32 v12, 2.0, v0
	v_mov_b32_e32 v13, v1
	v_mul_f32_e32 v0, 4.0, v0
	v_mul_f32_e32 v1, 2.0, v1
	v_subrev_f32_e32 v0, 1.0, v0
	v_subrev_f32_e32 v1, 1.0, v1
	v_mov_b32_e32 v2, s8
	v_mov_b32_e32 v3, 1.0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 1.0
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ ps_color   s[0:3] colour
	v_mov_b32_e32 v0, s0
	v_mov_b32_e32 v1, s1
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ ps_mrt2   s[0:3] colour 0, s[4:7] colour 1
	v_mov_b32_e32 v0, s0
	v_mov_b32_e32 v1, s1
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	v_mov_b32_e32 v4, s4
	v_mov_b32_e32 v5, s5
	v_mov_b32_e32 v6, s6
	v_mov_b32_e32 v7, s7
	exp mrt0 v0, v1, v2, v3
	exp mrt1 v4, v5, v6, v7 done vm
	s_endpgm

//@ ps_attr   s0: unused (one user SGPR), m0 from s1: colour = attr0
	s_mov_b32 m0, s1
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p1_f32_e32 v4, v0, attr0.z
	v_interp_p1_f32_e32 v5, v0, attr0.w
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	v_interp_p2_f32_e32 v4, v1, attr0.z
	v_interp_p2_f32_e32 v5, v1, attr0.w
	exp mrt0 v2, v3, v4, v5 done vm
	s_endpgm

//@ ps_cbuf   s[0:3] V# constants: colour = constants[4..7]
	s_buffer_load_dwordx4 s[4:7], s[0:3], 0x10
	v_mov_b32_e32 v0, s4
	v_mov_b32_e32 v1, s5
	v_mov_b32_e32 v2, s6
	v_mov_b32_e32 v3, s7
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ ps_cbuf_table   s[0:1] pointer to a table {V# constants}: colour = constants[0..3] (descriptor read from memory)
	s_load_dwordx4 s[4:7], s[0:1], 0x0
	s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0
	v_mov_b32_e32 v0, s8
	v_mov_b32_e32 v1, s9
	v_mov_b32_e32 v2, s10
	v_mov_b32_e32 v3, s11
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ ps_tex   s[0:7] T#, s[8:11] S#, m0 from s12: colour = texture(attr0.xy)
	s_mov_b32 m0, s12
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	image_sample v[4:7], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	exp mrt0 v4, v5, v6, v7 done vm
	s_endpgm

//@ ps_tex_kill   ps_tex, which discards where attr0.x is 0.5 or more
	s_mov_b32 m0, s12
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	image_sample v[4:7], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	v_cmpx_gt_f32_e32 0.5, v2
	exp mrt0 v4, v5, v6, v7 done vm
	s_endpgm

//@ ps_upscale   s[0:3] V# constants, s[4:11] T# motion, s[12:19] T# colour, s[20:23] S#: the bindings of an upscale pass; draws green
	s_buffer_load_dword s24, s[0:3], 0x34
	v_mov_b32_e32 v2, 0.5
	v_mov_b32_e32 v3, 0.5
	image_sample_lz v[4:7], v[2:3], s[4:11], s[20:23] dmask:0xf dim:SQ_RSRC_IMG_2D
	image_sample_lz v[8:11], v[2:3], s[12:19], s[20:23] dmask:0xf dim:SQ_RSRC_IMG_2D
	v_cvt_f32_u32_e32 v12, s24
	v_add_f32_e32 v4, v4, v8
	v_add_f32_e32 v4, v4, v12
	v_mul_f32_e32 v0, 0, v4
	v_mov_b32_e32 v1, 1.0
	exp mrt0 v0, v1, v0, v1 done vm
	s_endpgm

//@ ps_kill   discards where the pixel's x is odd; s[0:3] colour (SPI_PS_INPUT POS_X -> v2)
	v_cvt_u32_f32_e32 v4, v2
	v_and_b32_e32 v4, 1, v4
	v_cmpx_eq_u32_e32 0, v4
	v_mov_b32_e32 v0, s0
	v_mov_b32_e32 v1, s1
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	exp mrt0 v0, v1, v2, v3 done vm
	s_endpgm

//@ vs_table   s[8:9] vertex buffer table, s[10:11] attribute table (the engine's embedded fetch): pos v0.., attr v12..
	s_load_dword s16, s[10:11], 0x0
	s_load_dword s17, s[10:11], 0x4
	s_mov_b64 vcc, -1
	v_cndmask_b32_e32 v9, v8, v5, vcc
	s_load_dwordx4 s[20:23], s[8:9], 0x0
	s_load_dwordx4 s[24:27], s[8:9], 0x10
	buffer_load_format_xyzw v[0:3], v9, s[20:23], 0 idxen
	buffer_load_format_xyzw v[12:15], v9, s[24:27], 0 idxen
	exp pos0 v0, v1, v2, v3 done
	exp param0 v12, v13, v14, v15
	s_endpgm

//@ vs_counted   vs_full's triangle at depth 0, s[8:11] V# (stride 4): dst[0] += 1 for every vertex (a feedback store)
	v_mov_b32_e32 v10, 1
	v_mov_b32_e32 v11, 0
	buffer_atomic_add v10, v11, s[8:11], 0 idxen
	v_and_b32_e32 v0, 1, v5
	v_and_b32_e32 v1, 2, v5
	v_cvt_f32_u32_e32 v0, v0
	v_cvt_f32_u32_e32 v1, v1
	v_mul_f32_e32 v0, 4.0, v0
	v_mul_f32_e32 v1, 2.0, v1
	v_subrev_f32_e32 v0, 1.0, v0
	v_subrev_f32_e32 v1, 1.0, v1
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, 1.0
	exp pos0 v0, v1, v2, v3 done
	exp param0 v0, v1, v2, v3
	s_endpgm

//@ vs_counted_too   the same for another program
	v_mov_b32_e32 v11, 0
	v_mov_b32_e32 v10, 1
	buffer_atomic_add v10, v11, s[8:11], 0 idxen
	v_and_b32_e32 v0, 1, v5
	v_and_b32_e32 v1, 2, v5
	v_cvt_f32_u32_e32 v0, v0
	v_cvt_f32_u32_e32 v1, v1
	v_mul_f32_e32 v0, 4.0, v0
	v_mul_f32_e32 v1, 2.0, v1
	v_subrev_f32_e32 v0, 1.0, v0
	v_subrev_f32_e32 v1, 1.0, v1
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, 1.0
	exp pos0 v0, v1, v2, v3 done
	exp param0 v0, v1, v2, v3
	s_endpgm

//@ cs_append   s[0:3] V# (stride 4): dst[0] += 1 for every thread (atomic)
	v_mov_b32_e32 v1, 1
	v_mov_b32_e32 v2, 0
	buffer_atomic_add v1, v2, s[0:3], 0 idxen
	s_endpgm

//@ cs_srt   s[0:1] pointer to a table {V# dst}, s2 value, s3 group id: dst[i] = value + i (descriptor read from memory)
	s_load_dwordx4 s[4:7], s[0:1], 0x10
	s_lshl_b32 s8, s3, 6
	v_add_nc_u32_e32 v1, s8, v0
	v_add_nc_u32_e32 v2, s2, v1
	buffer_store_dword v2, v1, s[4:7], 0 idxen
	s_endpgm

//@ cs_lds   s[0:3] V# dst, s4 group id (64 threads): through LDS: dst[g*64+i] = lds[63-i] = (63-i)*3
	s_mov_b32 m0, -1
	v_mul_u32_u24_e32 v1, 3, v0
	v_lshlrev_b32_e32 v2, 2, v0
	ds_write_b32 v2, v1
	s_barrier
	v_sub_nc_u32_e32 v3, 63, v0
	v_lshlrev_b32_e32 v3, 2, v3
	ds_read_b32 v4, v3
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v5, s5, v0
	buffer_store_dword v4, v5, s[0:3], 0 idxen
	s_endpgm

//@ ps_tex_lod   s[0:7] T#, s[8:11] S#, s12 lod, m0 from s13: colour = textureLod(attr0.xy, lod)
	s_mov_b32 m0, s13
	v_interp_p1_f32_e32 v3, v0, attr0.x
	v_interp_p1_f32_e32 v4, v0, attr0.y
	v_interp_p2_f32_e32 v3, v1, attr0.x
	v_interp_p2_f32_e32 v4, v1, attr0.y
	v_mov_b32_e32 v5, s12
	image_sample_l v[6:9], v[3:5], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	exp mrt0 v6, v7, v8, v9 done vm
	s_endpgm

//@ ps_depth   s0 depth, s[4:7] colour: exports depth
	v_mov_b32_e32 v0, s4
	v_mov_b32_e32 v1, s5
	v_mov_b32_e32 v2, s6
	v_mov_b32_e32 v3, s7
	v_mov_b32_e32 v4, s0
	exp mrt0 v0, v1, v2, v3
	exp mrtz v4, off, off, off done vm
	s_endpgm

//@ ps_copy_depth   s[0:7] T#, the pixel's place in v2, v3 (POS_X, POS_Y): exports the texel of that place as its depth, no colour
	v_cvt_u32_f32_e32 v4, v2
	v_cvt_u32_f32_e32 v5, v3
	image_load v6, v[4:5], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D
	exp mrtz v6, off, off, off done vm
	s_endpgm

//@ ps_soft   s[0:7] T# depth, s[8:11] S#, s12 own depth, s13/s14 1 / size, the pixel's place in v2, v3: a particle that fades by the depth behind it: (0.5, 0, 0, 0.5) where own >= depth, else nothing
	v_mul_f32_e32 v4, s13, v2
	v_mul_f32_e32 v5, s14, v3
	image_sample_lz v6, v[4:5], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
	v_cmpx_ge_f32_e32 s12, v6
	v_mov_b32_e32 v0, 0.5
	v_mov_b32_e32 v1, 0
	exp mrt0 v0, v1, v1, v0 done vm
	s_endpgm

//@ cs_vec4   s[0:3] V# dst (stride 16), s4 group id (64 threads): dst[i] = (float i, 1, 2, 3)
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v0, s5, v0
	v_cvt_f32_u32_e32 v2, v0
	v_mov_b32_e32 v3, 1.0
	v_mov_b32_e32 v4, 2.0
	v_mov_b32_e32 v5, 0x40400000
	buffer_store_dwordx4 v[2:5], v0, s[0:3], 0 idxen
	s_endpgm

//@ cs_2d   s[0:3] V# dst (stride 4), s4 width, s5/s6 group id (8x8): dst[y*w+x] = x | y << 16
	s_lshl_b32 s5, s5, 3
	s_lshl_b32 s6, s6, 3
	v_add_nc_u32_e32 v0, s5, v0
	v_add_nc_u32_e32 v1, s6, v1
	v_mul_lo_u32 v2, v1, s4
	v_add_nc_u32_e32 v2, v2, v0
	v_lshlrev_b32_e32 v3, 16, v1
	v_or_b32_e32 v3, v3, v0
	buffer_store_dword v3, v2, s[0:3], 0 idxen
	s_endpgm

//@ cs_array_to_buffer   s[0:7] T# (2D array), s[8:11] V# dst (stride 16), s12 width, s13 slice, s14/s15 group id (8x8)
	s_lshl_b32 s14, s14, 3
	s_lshl_b32 s15, s15, 3
	v_add_nc_u32_e32 v0, s14, v0
	v_add_nc_u32_e32 v1, s15, v1
	v_mov_b32_e32 v2, s13
	image_load v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY unorm
	v_mul_lo_u32 v8, v1, s12
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[8:11], 0 idxen
	s_endpgm

//@ cs_mip_to_buffer   s[0:7] T#, s[8:11] V# dst (stride 16), s12 width, s13 mip, s14/s15 group id (8x8)
	s_lshl_b32 s14, s14, 3
	s_lshl_b32 s15, s15, 3
	v_add_nc_u32_e32 v0, s14, v0
	v_add_nc_u32_e32 v1, s15, v1
	v_mov_b32_e32 v2, s13
	image_load_mip v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	v_mul_lo_u32 v8, v1, s12
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[8:11], 0 idxen
	s_endpgm

//@ cs_volume_to_buffer   s[0:7] T# (3D), s[8:11] V# dst (stride 16), s12 width, s13 z, s14/s15 group id (8x8)
	s_lshl_b32 s14, s14, 3
	s_lshl_b32 s15, s15, 3
	v_add_nc_u32_e32 v0, s14, v0
	v_add_nc_u32_e32 v1, s15, v1
	v_mov_b32_e32 v2, s13
	image_load v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_3D unorm
	v_mul_lo_u32 v8, v1, s12
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[8:11], 0 idxen
	s_endpgm

//@ cs_formatted   s[0:3] V# src (formatted), s[4:7] V# dst (stride 16), s8 group id (64 threads): dst[i] = src[i]
	s_lshl_b32 s9, s8, 6
	v_add_nc_u32_e32 v0, s9, v0
	buffer_load_format_xyzw v[2:5], v0, s[0:3], 0 idxen
	buffer_store_dwordx4 v[2:5], v0, s[4:7], 0 idxen
	s_endpgm

//@ cs_gds   s0 group id (64 threads): every thread adds 1 to GDS dword 0
	s_mov_b32 m0, 0x10000
	v_mov_b32_e32 v1, 0
	v_mov_b32_e32 v2, 1
	ds_add_u32 v1, v2 gds
	s_endpgm

//@ ps_cube   s[0:7] T# (cube), s[8:11] S#, s12 face, m0 from s13: colour = the face at attr0.xy
	s_mov_b32 m0, s13
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	v_add_f32_e32 v2, 1.0, v2
	v_add_f32_e32 v3, 1.0, v3
	v_mov_b32_e32 v4, s12
	image_sample_lz v[5:8], v[2:4], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_CUBE
	exp mrt0 v5, v6, v7, v8 done vm
	s_endpgm

//@ ps_shadow   s[0:7] T# depth, s[8:11] S# (compare), s12 reference, m0 from s13: colour = compare(attr0.xy)
	s_mov_b32 m0, s13
	v_interp_p1_f32_e32 v3, v0, attr0.x
	v_interp_p1_f32_e32 v4, v0, attr0.y
	v_interp_p2_f32_e32 v3, v1, attr0.x
	v_interp_p2_f32_e32 v4, v1, attr0.y
	v_mov_b32_e32 v2, s12
	image_sample_c_lz v5, v[2:4], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
	v_mov_b32_e32 v6, 1.0
	exp mrt0 v5, v5, v5, v6 done vm
	s_endpgm

//@ vs_rotate   s[8:11] V# stride 32, s12 cos, s13 sin: rotates the position around z, z += x * 0.1 (exact position across programs)
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	v_mul_f32_e32 v10, s12, v0
	v_mul_f32_e32 v11, s13, v0
	v_mul_f32_e32 v12, s13, v1
	v_mul_f32_e32 v13, s12, v1
	v_sub_f32_e32 v10, v10, v12
	v_add_f32_e32 v11, v11, v13
	v_mov_b32_e32 v14, 0x3dcccccd
	v_mac_f32_e32 v2, v14, v10
	exp pos0 v10, v11, v2, v3 done
	exp param0 v10, v11, v2, v3
	s_endpgm

//@ vs_rotate2   vs_rotate with one more exported parameter (another program, the same position)
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	v_mul_f32_e32 v10, s12, v0
	v_mul_f32_e32 v11, s13, v0
	v_mul_f32_e32 v12, s13, v1
	v_mul_f32_e32 v13, s12, v1
	v_sub_f32_e32 v10, v10, v12
	v_add_f32_e32 v11, v11, v13
	v_mov_b32_e32 v14, 0x3dcccccd
	v_mac_f32_e32 v2, v14, v10
	v_mul_f32_e32 v20, v10, v11
	v_add_f32_e32 v21, v20, v2
	exp pos0 v10, v11, v2, v3 done
	exp param0 v20, v21, v2, v3
	s_endpgm

//@ vs_parts   vs_rotate with a second attribute at byte 16 and three parameters: it, it backwards, the position
	buffer_load_format_xyzw v[0:3], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[24:27], v5, s[8:11], 0 idxen offset:16
	v_mul_f32_e32 v10, s12, v0
	v_mul_f32_e32 v11, s13, v0
	v_mul_f32_e32 v12, s13, v1
	v_mul_f32_e32 v13, s12, v1
	v_sub_f32_e32 v10, v10, v12
	v_add_f32_e32 v11, v11, v13
	v_mov_b32_e32 v14, 0x3dcccccd
	v_mac_f32_e32 v2, v14, v10
	exp pos0 v10, v11, v2, v3 done
	exp param0 v24, v25, v26, v27
	exp param1 v27, v26, v25, v24
	exp param2 v10, v11, v2, v3
	s_endpgm

//@ ps_parts   vs_parts' parameters: colour = attr0.y, attr1.w, attr2.x, attr0.w
	s_mov_b32 m0, s1
	v_interp_p1_f32_e32 v2, v0, attr0.y
	v_interp_p1_f32_e32 v3, v0, attr1.w
	v_interp_p1_f32_e32 v4, v0, attr2.x
	v_interp_p1_f32_e32 v5, v0, attr0.w
	v_interp_p2_f32_e32 v2, v1, attr0.y
	v_interp_p2_f32_e32 v3, v1, attr1.w
	v_interp_p2_f32_e32 v4, v1, attr2.x
	v_interp_p2_f32_e32 v5, v1, attr0.w
	exp mrt0 v2, v3, v4, v5 done vm
	s_endpgm

//@ ps_parts2   vs_parts' parameters: colour = attr1.z, attr2.y, attr2.x, attr1.x
	s_mov_b32 m0, s1
	v_interp_p1_f32_e32 v2, v0, attr1.z
	v_interp_p1_f32_e32 v3, v0, attr2.y
	v_interp_p1_f32_e32 v4, v0, attr2.x
	v_interp_p1_f32_e32 v5, v0, attr1.x
	v_interp_p2_f32_e32 v2, v1, attr1.z
	v_interp_p2_f32_e32 v3, v1, attr2.y
	v_interp_p2_f32_e32 v4, v1, attr2.x
	v_interp_p2_f32_e32 v5, v1, attr1.x
	exp mrt0 v2, v3, v4, v5 done vm
	s_endpgm

//@ cs_image_pattern   s[0:7] storage T#, s8 scale (float), s9 slice, s10/s11 group id (8x8): img[x,y] = (x, y, x+y, 1) * scale
	s_lshl_b32 s10, s10, 3
	s_lshl_b32 s11, s11, 3
	v_add_nc_u32_e32 v0, s10, v0
	v_add_nc_u32_e32 v1, s11, v1
	v_cvt_f32_u32_e32 v4, v0
	v_cvt_f32_u32_e32 v5, v1
	v_add_f32_e32 v6, v4, v5
	v_mul_f32_e32 v4, s8, v4
	v_mul_f32_e32 v5, s8, v5
	v_mul_f32_e32 v6, s8, v6
	v_mov_b32_e32 v7, s8
	image_store v[4:7], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ cs_image_pattern_uint   s[0:7] storage T#, s8 add, s9 unused, s10/s11 group id (8x8): img[x,y] = x + y * 256 + add
	s_lshl_b32 s10, s10, 3
	s_lshl_b32 s11, s11, 3
	v_add_nc_u32_e32 v0, s10, v0
	v_add_nc_u32_e32 v1, s11, v1
	v_lshlrev_b32_e32 v4, 8, v1
	v_add_nc_u32_e32 v4, v4, v0
	v_add_nc_u32_e32 v4, s8, v4
	image_store v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ cs_image_atomic   s[0:7] storage T# (R32_UINT), s8 value, s9 unused, s10/s11 group id (8x8): img[x/2, y/2] += value
	s_lshl_b32 s10, s10, 3
	s_lshl_b32 s11, s11, 3
	v_add_nc_u32_e32 v0, s10, v0
	v_add_nc_u32_e32 v1, s11, v1
	v_lshrrev_b32_e32 v0, 1, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_mov_b32_e32 v4, s8
	image_atomic_add v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ cs_uint_image_to_buffer   s[0:7] T# (uint), s[8:11] V# dst (stride 4), s12 width, s13/s14 group id (8x8): dst = img.x
	s_lshl_b32 s13, s13, 3
	s_lshl_b32 s14, s14, 3
	v_add_nc_u32_e32 v0, s13, v0
	v_add_nc_u32_e32 v1, s14, v1
	image_load v2, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
	v_mul_lo_u32 v6, v1, s12
	v_add_nc_u32_e32 v6, v6, v0
	buffer_store_dword v2, v6, s[8:11], 0 idxen
	s_endpgm

//@ cs_volume_pattern   s[0:7] storage T# (3D), s8 scale, s9 unused, s10/s11/s12 group id (4x4x4): img = (x, y, z, 1) * scale
	s_lshl_b32 s10, s10, 2
	s_lshl_b32 s11, s11, 2
	s_lshl_b32 s12, s12, 2
	v_add_nc_u32_e32 v0, s10, v0
	v_add_nc_u32_e32 v1, s11, v1
	v_add_nc_u32_e32 v2, s12, v2
	v_cvt_f32_u32_e32 v4, v0
	v_cvt_f32_u32_e32 v5, v1
	v_cvt_f32_u32_e32 v6, v2
	v_mul_f32_e32 v4, s8, v4
	v_mul_f32_e32 v5, s8, v5
	v_mul_f32_e32 v6, s8, v6
	v_mov_b32_e32 v7, s8
	image_store v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_3D unorm
	s_endpgm

//@ cs_array_pattern   s[0:7] storage T# (2D array), s8 scale, s9 slice, s10/s11 group id (8x8): img[x,y,slice] = (x, y, slice, 1) * scale
	s_lshl_b32 s10, s10, 3
	s_lshl_b32 s11, s11, 3
	v_add_nc_u32_e32 v0, s10, v0
	v_add_nc_u32_e32 v1, s11, v1
	v_mov_b32_e32 v2, s9
	v_cvt_f32_u32_e32 v4, v0
	v_cvt_f32_u32_e32 v5, v1
	v_cvt_f32_u32_e32 v6, v2
	v_mul_f32_e32 v4, s8, v4
	v_mul_f32_e32 v5, s8, v5
	v_mul_f32_e32 v6, s8, v6
	v_mov_b32_e32 v7, s8
	image_store v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY unorm
	s_endpgm

//@ cs_sample   s[0:7] T#, s[8:11] S#, s[12:15] V# dst (stride 16), s16/s17 group id (8x8, 64 wide): dst = sample_lz((x+.5)/64, (y+.5)/64)
	s_lshl_b32 s16, s16, 3
	s_lshl_b32 s17, s17, 3
	v_add_nc_u32_e32 v0, s16, v0
	v_add_nc_u32_e32 v1, s17, v1
	v_cvt_f32_u32_e32 v2, v0
	v_cvt_f32_u32_e32 v3, v1
	v_add_f32_e32 v2, 0.5, v2
	v_add_f32_e32 v3, 0.5, v3
	v_mul_f32_e32 v2, 0x3c800000, v2
	v_mul_f32_e32 v3, 0x3c800000, v3
	image_sample_lz v[4:7], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	v_lshlrev_b32_e32 v8, 6, v1
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[12:15], 0 idxen
	s_endpgm

//@ cs_gather   s[0:7] T#, s[8:11] S#, s[12:15] V# dst (stride 16), s16/s17 group id (8x8, 64 wide): dst = gather4_lz red
	s_lshl_b32 s16, s16, 3
	s_lshl_b32 s17, s17, 3
	v_add_nc_u32_e32 v0, s16, v0
	v_add_nc_u32_e32 v1, s17, v1
	v_cvt_f32_u32_e32 v2, v0
	v_cvt_f32_u32_e32 v3, v1
	v_mul_f32_e32 v2, 0x3c800000, v2
	v_mul_f32_e32 v3, 0x3c800000, v3
	image_gather4_lz v[4:7], v[2:3], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
	v_lshlrev_b32_e32 v8, 6, v1
	v_add_nc_u32_e32 v8, v8, v0
	buffer_store_dwordx4 v[4:7], v8, s[12:15], 0 idxen
	s_endpgm

//@ cs_global_copy   s[0:1] src address, s[4:7] V# dst (stride 4), s8 xor, s9 group id (64 threads): loads through a computed pointer
	s_lshl_b32 s10, s9, 6
	v_add_nc_u32_e32 v0, s10, v0
	v_lshlrev_b32_e32 v1, 2, v0
	v_add_co_u32 v2, vcc, s0, v1
	v_mov_b32_e32 v3, s1
	v_add_co_ci_u32_e32 v3, vcc, 0, v3, vcc
	global_load_dword v4, v[2:3], off
	v_xor_b32_e32 v4, s8, v4
	buffer_store_dword v4, v0, s[4:7], 0 idxen
	s_endpgm

//@ cs_linked_list   s[0:1] address of the first node {next lo, next hi, value, -}, s[4:7] V# dst: a pointer chase of 4 nodes, dst[thread] = sum of the values
	v_mov_b32_e32 v10, s0
	v_mov_b32_e32 v11, s1
	v_mov_b32_e32 v12, 0
	s_mov_b32 s8, 4
.Lnext:
	global_load_dwordx3 v[13:15], v[10:11], off
	v_add_nc_u32_e32 v12, v12, v15
	v_mov_b32_e32 v10, v13
	v_mov_b32_e32 v11, v14
	s_sub_u32 s8, s8, 1
	s_cmp_lg_u32 s8, 0
	s_cbranch_scc1 .Lnext
	buffer_store_dword v12, v0, s[4:7], 0 idxen
	s_endpgm

//@ cs_wave   s[0:3] V# dst (stride 16), s4 group id (64 threads): dst[i] = (lane index, active lanes, first lane's i*3, i odd ? 7 : 9)
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v1, s5, v0
	v_mbcnt_lo_u32_b32 v2, -1, 0
	v_mbcnt_hi_u32_b32 v2, -1, v2
	s_bcnt1_i32_b64 s6, exec
	v_mov_b32_e32 v3, s6
	v_mul_u32_u24_e32 v4, 3, v0
	v_readfirstlane_b32 s7, v4
	v_mov_b32_e32 v4, s7
	v_mov_b32_e32 v5, 9
	v_and_b32_e32 v6, 1, v0
	v_cmp_eq_u32_e32 vcc, 1, v6
	s_and_saveexec_b64 s[8:9], vcc
	v_mov_b32_e32 v5, 7
	s_mov_b64 exec, s[8:9]
	buffer_store_dwordx4 v[2:5], v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_loop   s[0:3] V# dst (stride 4), s4 group id (64 threads): dst[i] = i*(i+1)/2, by a loop of i rounds (divergent)
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v1, s5, v0
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v3, 0
	s_mov_b64 s[10:11], exec
.Lloop:
	v_cmp_lt_u32_e32 vcc, v3, v0
	s_and_b64 exec, exec, vcc
	s_cbranch_execz .Ldone
	v_add_nc_u32_e32 v3, 1, v3
	v_add_nc_u32_e32 v2, v2, v3
	s_branch .Lloop
.Ldone:
	s_mov_b64 exec, s[10:11]
	buffer_store_dword v2, v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_waterfall   s[0:1] address of a table of 4 V#s, s[4:7] V# dst, s8 group id (64 threads): dst[i] = table[i & 3][i] (descriptor picked per thread)
	v_and_b32_e32 v1, 3, v0
	s_mov_b64 s[20:21], exec
.Lfall:
	v_readfirstlane_b32 s9, v1
	v_cmp_eq_u32_e32 vcc, s9, v1
	s_and_saveexec_b64 s[22:23], vcc
	s_lshl_b32 s9, s9, 4
	s_load_dwordx4 s[12:15], s[0:1], s9
	buffer_load_dword v2, v0, s[12:15], 0 idxen
	s_xor_b64 exec, exec, s[22:23]
	s_cbranch_execnz .Lfall
	s_mov_b64 exec, s[20:21]
	buffer_store_dword v2, v0, s[4:7], 0 idxen
	s_endpgm

//@ cs_bytes   s[0:3] V# src (raw bytes), s[4:7] V# dst (stride 16), s8 group id (64 threads): dst[i] = (u8 at i, s8 at i, u16 at 2i, dword at i unaligned)
	v_mov_b32_e32 v1, v0
	buffer_load_ubyte v2, v1, s[0:3], 0 offen
	buffer_load_sbyte v3, v1, s[0:3], 0 offen
	v_lshlrev_b32_e32 v6, 1, v0
	buffer_load_ushort v4, v6, s[0:3], 0 offen
	v_lshlrev_b32_e32 v7, 2, v0
	buffer_load_dword v5, v7, s[0:3], 0 offen
	buffer_store_dwordx4 v[2:5], v0, s[4:7], 0 idxen
	s_endpgm

//@ cs_resinfo   s[0:7] T#, s[8:11] V# dst: dst[0] = (width, height, depth, levels)
	v_mov_b32_e32 v1, 0
	image_get_resinfo v[2:5], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	v_mov_b32_e32 v6, 0
	buffer_store_dwordx4 v[2:5], v6, s[8:11], 0 idxen
	s_endpgm

//@ cs_thread_dims   s[0:3] V# dst (stride 4), s4 group id (64 threads): dst[group * 64 + thread] = 1 (partial last group)
	s_lshl_b32 s5, s4, 6
	v_add_nc_u32_e32 v1, s5, v0
	v_mov_b32_e32 v2, 1
	buffer_store_dword v2, v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_fill64   s[0:3] V# dst (stride 8), s4/s5 the two dwords, s6 group id (64 threads): the clear of a 64-bit target through its memory
	s_lshl_b32 s7, s6, 6
	v_add_nc_u32_e32 v1, s7, v0
	v_mov_b32_e32 v2, s4
	v_mov_b32_e32 v3, s5
	buffer_store_dwordx2 v[2:3], v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_fill128   s[0:3] V# dst (stride 16), s[4:7] the four dwords, s8 group id (64 threads)
	s_lshl_b32 s9, s8, 6
	v_add_nc_u32_e32 v1, s9, v0
	v_mov_b32_e32 v2, s4
	v_mov_b32_e32 v3, s5
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v5, s7
	buffer_store_dwordx4 v[2:5], v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_fill_sdk   s[0:3] V# dst (stride 4), s[4:7] pattern, s8 count, s9 group id (64 threads): the SDK's fill kernel, thread i stores pattern[i & 3]
	s_lshl_b32 s10, s9, 6
	v_add_nc_u32_e32 v1, s10, v0
	v_cmp_gt_u32_e32 vcc, s8, v1
	s_and_saveexec_b64 s[12:13], vcc
	v_and_b32_e32 v2, 1, v1
	v_cmp_eq_u32_e32 vcc, 1, v2
	v_mov_b32_e32 v3, s4
	v_mov_b32_e32 v4, s5
	v_cndmask_b32_e32 v3, v3, v4, vcc
	v_mov_b32_e32 v5, s6
	v_mov_b32_e32 v6, s7
	v_cndmask_b32_e32 v5, v5, v6, vcc
	v_and_b32_e32 v2, 2, v1
	v_cmp_eq_u32_e32 vcc, 2, v2
	v_cndmask_b32_e32 v3, v3, v5, vcc
	buffer_store_dword v3, v1, s[0:3], 0 idxen
	s_endpgm

//@ vs_ngg   native NGG with culling: s[8:11] V# stride 32, s12 x step per instance. Vertices through LDS; a primitive whose first vertex has x < -0.5 is exported as null
	s_and_b32 s20, s3, 0xff
	s_bfe_u32 s21, s3, 0x80008
	s_bfe_u32 s22, s2, 0x9000c
	s_bfe_u32 s23, s2, 0x90016
	s_lshl_b32 s23, s23, 12
	s_or_b32 m0, s23, s22
	s_sendmsg 9
	v_mbcnt_lo_u32_b32 v20, -1, 0
	v_mbcnt_hi_u32_b32 v20, -1, v20
	v_mov_b32_e32 v31, v0
	v_mov_b32_e32 v32, v1
	v_cmp_gt_u32_e32 vcc, s20, v20
	s_and_saveexec_b64 s[26:27], vcc
	buffer_load_format_xyzw v[10:13], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[14:17], v5, s[8:11], 0 idxen offset:16
	v_cvt_f32_u32_e32 v9, v8
	v_mul_f32_e32 v9, s12, v9
	v_add_f32_e32 v10, v10, v9
	v_lshlrev_b32_e32 v21, 4, v20
	ds_write_b64 v21, v[10:11]
	ds_write_b64 v21, v[12:13] offset:8
	s_mov_b64 exec, s[26:27]
	s_barrier
	v_cmp_gt_u32_e32 vcc, s21, v20
	s_and_saveexec_b64 s[26:27], vcc
	v_bfe_u32 v22, v31, 2, 14
	v_lshrrev_b32_e32 v23, 18, v31
	v_bfe_u32 v24, v32, 2, 14
	v_lshlrev_b32_e32 v25, 4, v22
	ds_read_b32 v26, v25
	v_mov_b32_e32 v27, 0
	v_mov_b32_e32 v28, 0x80000000
	v_cmp_gt_f32_e32 vcc, -0.5, v26
	v_cndmask_b32_e32 v27, v27, v28, vcc
	v_lshlrev_b32_e32 v23, 10, v23
	v_lshlrev_b32_e32 v24, 20, v24
	v_or_b32_e32 v22, v22, v23
	v_or_b32_e32 v22, v22, v24
	v_or_b32_e32 v22, v22, v27
	exp prim v22, off, off, off done
	s_mov_b64 exec, s[26:27]
	v_cmp_gt_u32_e32 vcc, s20, v20
	s_and_saveexec_b64 s[26:27], vcc
	exp pos0 v10, v11, v12, v13 done
	exp param0 v14, v15, v16, v17
	s_endpgm

//@ vs_ngg_wide   vs_ngg in several waves and with 12 parameters: 180 vertices of it are too much for one Metal mesh threadgroup
	s_and_b32 s20, s3, 0xff
	s_bfe_u32 s21, s3, 0x80008
	s_bfe_u32 s22, s2, 0x9000c
	s_bfe_u32 s23, s2, 0x90016
	s_lshl_b32 s23, s23, 12
	s_or_b32 m0, s23, s22
	s_sendmsg 9
	v_mbcnt_lo_u32_b32 v20, -1, 0
	v_mbcnt_hi_u32_b32 v20, -1, v20
	v_mov_b32_e32 v31, v0
	v_mov_b32_e32 v32, v1
	v_cmp_gt_u32_e32 vcc, s20, v20
	s_and_saveexec_b64 s[26:27], vcc
	buffer_load_format_xyzw v[10:13], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[14:17], v5, s[8:11], 0 idxen offset:16
	v_cvt_f32_u32_e32 v9, v8
	v_mul_f32_e32 v9, s12, v9
	v_add_f32_e32 v10, v10, v9
	s_bfe_u32 s24, s3, 0x40018
	s_lshl_b32 s24, s24, 10
	v_lshlrev_b32_e32 v21, 4, v20
	v_add_nc_u32_e32 v21, s24, v21
	ds_write_b64 v21, v[10:11]
	ds_write_b64 v21, v[12:13] offset:8
	s_mov_b64 exec, s[26:27]
	s_barrier
	v_cmp_gt_u32_e32 vcc, s21, v20
	s_and_saveexec_b64 s[26:27], vcc
	v_bfe_u32 v22, v31, 2, 14
	v_lshrrev_b32_e32 v23, 18, v31
	v_bfe_u32 v24, v32, 2, 14
	v_lshlrev_b32_e32 v25, 4, v22
	ds_read_b32 v26, v25
	v_mov_b32_e32 v27, 0
	v_mov_b32_e32 v28, 0x80000000
	v_cmp_gt_f32_e32 vcc, -0.5, v26
	v_cndmask_b32_e32 v27, v27, v28, vcc
	v_lshlrev_b32_e32 v23, 10, v23
	v_lshlrev_b32_e32 v24, 20, v24
	v_or_b32_e32 v22, v22, v23
	v_or_b32_e32 v22, v22, v24
	v_or_b32_e32 v22, v22, v27
	exp prim v22, off, off, off done
	s_mov_b64 exec, s[26:27]
	v_cmp_gt_u32_e32 vcc, s20, v20
	s_and_saveexec_b64 s[26:27], vcc
	exp pos0 v10, v11, v12, v13 done
	exp param0 v14, v15, v16, v17
	exp param1 v14, v15, v16, v17
	exp param2 v14, v15, v16, v17
	exp param3 v14, v15, v16, v17
	exp param4 v14, v15, v16, v17
	exp param5 v14, v15, v16, v17
	exp param6 v14, v15, v16, v17
	exp param7 v14, v15, v16, v17
	exp param8 v14, v15, v16, v17
	exp param9 v14, v15, v16, v17
	exp param10 v14, v15, v16, v17
	exp param11 v14, v15, v16, v17
	s_endpgm

//@ gs_quads   a merged ES+GS through LDS, as the SDK's compiler makes it: one point -> a quad. s[8:11] V# points stride 32 {pos, attr}, s12/s13 the quad's size
	s_and_b32 s20, s3, 0xff
	s_bfe_u32 s21, s3, 0x80008
	s_bfe_u32 s23, s2, 0x90016
	s_bfe_u32 s24, s3, 0x40018
	s_lshl_b32 s24, s24, 6
	v_mbcnt_lo_u32_b32 v19, -1, 0
	v_mbcnt_hi_u32_b32 v19, -1, v19
	v_add_nc_u32_e32 v20, s24, v19
	v_mov_b32_e32 v31, v0
	v_cmp_gt_u32_e32 vcc, s20, v19
	s_and_saveexec_b64 s[26:27], vcc
	buffer_load_format_xyzw v[10:13], v5, s[8:11], 0 idxen
	buffer_load_format_xyzw v[14:17], v5, s[8:11], 0 idxen offset:16
	v_lshlrev_b32_e32 v21, 5, v20
	ds_write_b64 v21, v[10:11]
	ds_write_b64 v21, v[12:13] offset:8
	ds_write_b64 v21, v[14:15] offset:16
	ds_write_b64 v21, v[16:17] offset:24
	s_mov_b64 exec, s[26:27]
	s_barrier
	v_cmp_gt_u32_e32 vcc, s21, v19
	s_and_saveexec_b64 s[26:27], vcc
	v_bfe_u32 v22, v31, 2, 14
	v_lshlrev_b32_e32 v25, 5, v22
	ds_read_b64 v[10:11], v25
	ds_read_b64 v[12:13], v25 offset:8
	ds_read_b64 v[14:15], v25 offset:16
	ds_read_b64 v[16:17], v25 offset:24
	v_lshlrev_b32_e32 v26, 7, v20
	v_add_nc_u32_e32 v26, 0x800, v26
	v_add_f32_e32 v28, s12, v10
	v_add_f32_e32 v29, s13, v11
	v_mov_b32_e32 v27, v10
	v_mov_b32_e32 v30, v11
	ds_write_b32 v26, v27
	ds_write_b32 v26, v30 offset:4
	ds_write_b64 v26, v[12:13] offset:8
	ds_write_b64 v26, v[14:15] offset:16
	ds_write_b64 v26, v[16:17] offset:24
	ds_write_b32 v26, v28 offset:32
	ds_write_b32 v26, v30 offset:36
	ds_write_b64 v26, v[12:13] offset:40
	ds_write_b64 v26, v[14:15] offset:48
	ds_write_b64 v26, v[16:17] offset:56
	ds_write_b32 v26, v27 offset:64
	ds_write_b32 v26, v29 offset:68
	ds_write_b64 v26, v[12:13] offset:72
	ds_write_b64 v26, v[14:15] offset:80
	ds_write_b64 v26, v[16:17] offset:88
	ds_write_b32 v26, v28 offset:96
	ds_write_b32 v26, v29 offset:100
	ds_write_b64 v26, v[12:13] offset:104
	ds_write_b64 v26, v[14:15] offset:112
	ds_write_b64 v26, v[16:17] offset:120
	s_mov_b64 exec, s[26:27]
	s_barrier
	s_lshl_b32 s28, s23, 2
	s_lshl_b32 s29, s23, 1
	s_cmp_lg_u32 s24, 0
	s_cbranch_scc1 1f
	s_lshl_b32 s25, s29, 12
	s_or_b32 m0, s25, s28
	s_sendmsg 9
1:
	v_cmp_gt_u32_e32 vcc, s29, v20
	s_and_saveexec_b64 s[26:27], vcc
	v_lshrrev_b32_e32 v22, 1, v20
	v_lshlrev_b32_e32 v22, 2, v22
	v_and_b32_e32 v23, 1, v20
	v_lshlrev_b32_e32 v24, 1, v23
	v_add_nc_u32_e32 v24, v22, v24
	v_add_nc_u32_e32 v25, 1, v22
	v_add_nc_u32_e32 v26, 2, v22
	v_add_nc_u32_e32 v26, v26, v23
	v_lshlrev_b32_e32 v25, 10, v25
	v_lshlrev_b32_e32 v26, 20, v26
	v_or_b32_e32 v24, v24, v25
	v_or_b32_e32 v24, v24, v26
	exp prim v24, off, off, off done
	s_mov_b64 exec, s[26:27]
	v_cmp_gt_u32_e32 vcc, s28, v20
	s_and_saveexec_b64 s[26:27], vcc
	v_lshlrev_b32_e32 v21, 5, v20
	v_add_nc_u32_e32 v21, 0x800, v21
	ds_read_b64 v[10:11], v21
	ds_read_b64 v[12:13], v21 offset:8
	ds_read_b64 v[14:15], v21 offset:16
	ds_read_b64 v[16:17], v21 offset:24
	exp pos0 v10, v11, v12, v13 done
	exp param0 v14, v15, v16, v17
	s_endpgm

//@ cs_light   the lighting pass of the test frame. s[0:1] table {T# albedo, T# normal, T# shadow (256x256), storage T# out (320x180)}, s2/s3 group id (8x8): out = albedo * shadow + normal.z * 0.1
	s_load_dwordx8 s[8:15], s[0:1], 0x0
	s_load_dwordx8 s[16:23], s[0:1], 0x20
	s_load_dwordx8 s[24:31], s[0:1], 0x40
	s_load_dwordx8 s[32:39], s[0:1], 0x60
	s_lshl_b32 s2, s2, 3
	s_lshl_b32 s3, s3, 3
	v_add_nc_u32_e32 v0, s2, v0
	v_add_nc_u32_e32 v1, s3, v1
	image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	image_load v[8:11], v[0:1], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	v_cvt_f32_u32_e32 v12, v0
	v_cvt_f32_u32_e32 v13, v1
	v_mul_f32_e32 v12, 0x3f4ccccd, v12
	v_mul_f32_e32 v13, 0x3fb60b61, v13
	v_cvt_u32_f32_e32 v12, v12
	v_cvt_u32_f32_e32 v13, v13
	image_load v14, v[12:13], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
	v_mul_f32_e32 v15, 0x3dcccccd, v10
	v_mul_f32_e32 v4, v4, v14
	v_mul_f32_e32 v5, v5, v14
	v_mul_f32_e32 v6, v6, v14
	v_add_f32_e32 v4, v4, v15
	v_add_f32_e32 v5, v5, v15
	v_add_f32_e32 v6, v6, v15
	v_mov_b32_e32 v7, 1.0
	image_store v[4:7], v[0:1], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ ps_composite   the last pass of the test frame. s[0:1] table {T# scene, T# bloom, T# hud, S# point, S# linear}, m0 from s2: hud.a * (scene + bloom / 4) + hud
	s_mov_b32 m0, s2
	v_interp_p1_f32_e32 v2, v0, attr0.x
	v_interp_p1_f32_e32 v3, v0, attr0.y
	v_interp_p2_f32_e32 v2, v1, attr0.x
	v_interp_p2_f32_e32 v3, v1, attr0.y
	s_load_dwordx8 s[8:15], s[0:1], 0x0
	s_load_dwordx8 s[16:23], s[0:1], 0x20
	s_load_dwordx8 s[24:31], s[0:1], 0x40
	s_load_dwordx4 s[32:35], s[0:1], 0x60
	s_load_dwordx4 s[36:39], s[0:1], 0x70
	image_sample_lz v[4:7], v[2:3], s[8:15], s[32:35] dmask:0xf dim:SQ_RSRC_IMG_2D
	image_sample_lz v[8:11], v[2:3], s[16:23], s[36:39] dmask:0xf dim:SQ_RSRC_IMG_2D
	image_sample_lz v[12:15], v[2:3], s[24:31], s[32:35] dmask:0xf dim:SQ_RSRC_IMG_2D
	v_mul_f32_e32 v8, 0x3e800000, v8
	v_mul_f32_e32 v9, 0x3e800000, v9
	v_mul_f32_e32 v10, 0x3e800000, v10
	v_add_f32_e32 v4, v4, v8
	v_add_f32_e32 v5, v5, v9
	v_add_f32_e32 v6, v6, v10
	v_mul_f32_e32 v4, v4, v15
	v_mul_f32_e32 v5, v5, v15
	v_mul_f32_e32 v6, v6, v15
	v_add_f32_e32 v4, v4, v12
	v_add_f32_e32 v5, v5, v13
	v_add_f32_e32 v6, v6, v14
	v_mov_b32_e32 v7, 1.0
	exp mrt0 v4, v5, v6, v7 done vm
	s_endpgm

//@ cs_all_ones   s[0:3] V# dst (stride 16), s[4:7] V# src, s8 group id (64 threads): all-ones words through moves, selects, minimum and a float compare: dst[i] = (-1, i odd ? -1 : i, min_u32(src[i], -1), src[i] == -1)
	s_lshl_b32 s9, s8, 6
	v_add_nc_u32_e32 v1, s9, v0
	v_mov_b32_e32 v2, -1
	v_and_b32_e32 v6, 1, v1
	v_cmp_eq_u32_e32 vcc, 1, v6
	v_cndmask_b32_e32 v3, v1, v2, vcc
	buffer_load_dword v7, v1, s[4:7], 0 idxen
	v_min_u32_e32 v4, v7, v2
	v_cmp_eq_u32_e32 vcc, -1, v7
	v_cndmask_b32_e64 v5, 0, 1, vcc
	buffer_store_dwordx4 v[2:5], v1, s[0:3], 0 idxen
	s_endpgm

//@ cs_image_max64   s[0:7] storage T# (R32G32_UINT), s8/s9 group id (8x8): img[x/2, y/2] = max64(img, low y even ? 1000 : x, high y)
	s_lshl_b32 s8, s8, 3
	s_lshl_b32 s9, s9, 3
	v_add_nc_u32_e32 v2, s8, v0
	v_add_nc_u32_e32 v3, s9, v1
	v_and_b32_e32 v6, 1, v3
	v_cmp_eq_u32_e32 vcc, 0, v6
	v_mov_b32_e32 v7, 0x3e8
	v_cndmask_b32_e32 v4, v2, v7, vcc
	v_mov_b32_e32 v5, v3
	v_lshrrev_b32_e32 v0, 1, v2
	v_lshrrev_b32_e32 v1, 1, v3
	image_atomic_umax v[4:5], v[0:1], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm
	s_endpgm

//@ cs_buffer_max64   s[0:3] V# (stride 8), s4 group id (64 threads): dst[0] = max64(dst[0], low 63 - i, high i)
	v_sub_nc_u32_e32 v1, 63, v0
	v_mov_b32_e32 v2, v0
	v_mov_b32_e32 v3, 0
	buffer_atomic_umax_x2 v[1:2], v3, s[0:3], 0 idxen
	s_endpgm

//@ cs_wave_scan   s[0:3] V# dst (stride 4), 64 threads, one group: dst[i] = the sum of 2j + 1 for j = 0 .. i, as compilers make a prefix sum of a wave (lanes of a row by DPP, rows by PERMLANEX16, halves by READLANE)
	s_mov_b32 s6, -1
	v_lshlrev_b32_e32 v1, 1, v0
	v_add_nc_u32_e32 v1, 1, v1
	v_add_nc_u32_dpp v1, v1, v1 row_shr:1 row_mask:0xf bank_mask:0xf
	v_add_nc_u32_dpp v1, v1, v1 row_shr:2 row_mask:0xf bank_mask:0xf
	v_add_nc_u32_dpp v1, v1, v1 row_shr:4 row_mask:0xf bank_mask:0xf
	v_add_nc_u32_dpp v1, v1, v1 row_shr:8 row_mask:0xf bank_mask:0xf
	v_permlanex16_b32 v2, v1, s6, s6
	v_add_nc_u32_dpp v1, v2, v1 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
	v_readlane_b32 s5, v1, 31
	s_mov_b32 exec_lo, 0
	v_add_nc_u32_e32 v1, s5, v1
	s_mov_b32 exec_lo, s6
	buffer_store_dword v1, v0, s[0:3], 0 idxen
	s_endpgm

//@ cs_rays   s[0:3] hierarchy V#, s[4:7] V# dst (stride 4), s8 root node pointer, s9 group id (64 threads): a ray from (-4, -4, -4) along (1, 1, 1) goes from node to first child until there is none (-1); dst[i] = the nodes it tested
	s_lshl_b32 s10, s9, 6
	v_add_nc_u32_e32 v1, s10, v0
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v20, s8
	v_mov_b32_e32 v21, 0x7f7fffff
	v_mov_b32_e32 v22, -4.0
	v_mov_b32_e32 v23, -4.0
	v_mov_b32_e32 v24, -4.0
	v_mov_b32_e32 v25, 1.0
	v_mov_b32_e32 v26, 1.0
	v_mov_b32_e32 v27, 1.0
	v_mov_b32_e32 v28, 1.0
	v_mov_b32_e32 v29, 1.0
	v_mov_b32_e32 v30, 1.0
	s_mov_b64 s[12:13], exec
.Lray:
	image_bvh_intersect_ray v[16:19], v[20:30], s[0:3]
	v_add_nc_u32_e32 v2, 1, v2
	v_mov_b32_e32 v20, v16
	v_cmp_ne_u32_e32 vcc, -1, v16
	s_and_b64 exec, exec, vcc
	s_cbranch_execnz .Lray
	s_mov_b64 exec, s[12:13]
	buffer_store_dword v2, v1, s[4:7], 0 idxen
	s_endpgm

//@ cs_bvh    s[0:3] hierarchy V#, s[4:7] V# cases (stride 64: node pointer, extent, origin, direction, 1 / direction), s[8:11] V# dst (stride 16), s12 group id (64 threads): dst[i] = what the ray of case i makes of its node
	s_lshl_b32 s13, s12, 6
	v_add_nc_u32_e32 v1, s13, v0
	buffer_load_dwordx4 v[20:23], v1, s[4:7], 0 idxen
	buffer_load_dwordx4 v[24:27], v1, s[4:7], 0 idxen offset:16
	buffer_load_dwordx3 v[28:30], v1, s[4:7], 0 idxen offset:32
	s_waitcnt 0
	image_bvh_intersect_ray v[16:19], v[20:30], s[0:3]
	s_waitcnt 0
	buffer_store_dwordx4 v[16:19], v1, s[8:11], 0 idxen
	s_endpgm

//@ cs_cull   s[0:3] V# (stride 4) of records of 8 dwords (count, instances, first, base, first instance, -, items, -), s4 group id (64 threads): record[group]: instances += items, which are counted one by one
	s_lshl_b32 s5, s4, 3
	s_add_u32 s6, s5, 6
	s_add_u32 s7, s5, 1
	v_mov_b32_e32 v1, s6
	v_mov_b32_e32 v4, s7
	buffer_load_dword v2, v1, s[0:3], 0 idxen
	s_waitcnt 0
	v_mov_b32_e32 v3, 0
	s_mov_b64 s[10:11], exec
.Lcull:
	v_cmp_lt_u32_e32 vcc, v0, v2
	s_and_b64 exec, exec, vcc
	s_cbranch_execz .Lculled
	v_add_nc_u32_e32 v3, 1, v3
	v_add_nc_u32_e32 v0, 64, v0
	s_branch .Lcull
.Lculled:
	s_mov_b64 exec, s[10:11]
	buffer_atomic_add v3, v4, s[0:3], 0 idxen
	s_endpgm
