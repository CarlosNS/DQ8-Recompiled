#version 450

// A picture as it is, for a display whose circuits both read the same pixels.
layout(location = 0) in highp vec2 position;
layout(set = 2, binding = 0) uniform mediump sampler2D picture;
layout(set = 3, binding = 0) uniform CopyParams {
    highp vec4 part; // of the texture: where it starts and how much of it
} params;
layout(location = 0) out mediump vec4 outColor;

void main() {
    outColor = vec4(texture(picture, params.part.xy + position * params.part.zw).rgb, 1.0);
}
