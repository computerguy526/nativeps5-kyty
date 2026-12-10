#version 450
// psm_shaderval: the vertex shader of the pixel shader tests (position + 16 attributes passed on).
layout(location = 0) in vec4 p;
layout(location = 1) in vec4 a0;
layout(location = 2) in vec4 a1;
layout(location = 3) in vec4 a2;
layout(location = 4) in vec4 a3;
layout(location = 5) in vec4 a4;
layout(location = 6) in vec4 a5;
layout(location = 7) in vec4 a6;
layout(location = 8) in vec4 a7;
layout(location = 9) in vec4 a8;
layout(location = 10) in vec4 a9;
layout(location = 11) in vec4 a10;
layout(location = 12) in vec4 a11;
layout(location = 13) in vec4 a12;
layout(location = 14) in vec4 a13;
layout(location = 15) in vec4 a14;
layout(location = 16) in vec4 a15;
layout(location = 0) out vec4 v0;
layout(location = 1) out vec4 v1;
layout(location = 2) out vec4 v2;
layout(location = 3) out vec4 v3;
layout(location = 4) out vec4 v4;
layout(location = 5) out vec4 v5;
layout(location = 6) out vec4 v6;
layout(location = 7) out vec4 v7;
layout(location = 8) out vec4 v8;
layout(location = 9) out vec4 v9;
layout(location = 10) out vec4 v10;
layout(location = 11) out vec4 v11;
layout(location = 12) out vec4 v12;
layout(location = 13) out vec4 v13;
layout(location = 14) out vec4 v14;
layout(location = 15) out vec4 v15;
void main() {
	gl_Position = p;
	v0 = a0; v1 = a1; v2 = a2; v3 = a3; v4 = a4; v5 = a5; v6 = a6; v7 = a7;
	v8 = a8; v9 = a9; v10 = a10; v11 = a11; v12 = a12; v13 = a13; v14 = a14; v15 = a15;
}
