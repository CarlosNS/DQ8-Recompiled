#version 450

// Pages of one render target copied into another, as part of the pass that
// draws there next. A copy command does the same, but the PowerVR driver makes
// a job of its own of each, and fences between it and the passes around it:
// half a millisecond apiece.

precision highp float;

// The texture coordinates are texels of the source.
layout(location = 0) in highp vec2 vTexCoord;

layout(set = 2, binding = 0) uniform mediump sampler2D gsTexture;

// The backend writes the attachment it wants over the location 7
// (freezeVariant in sdlgpu_device.cpp).
layout(location = 7) out mediump vec4 outColor;
#ifdef DQ8_SECOND_OUTPUT
layout(location = 0) out mediump vec4 outFirst;
#endif

void main() {
    outColor = texture(gsTexture, vTexCoord / vec2(textureSize(gsTexture, 0)));
#ifdef DQ8_SECOND_OUTPUT
    outFirst = outColor;
#endif
}
