#version 450

// The picture enlarged as if each of its pixels were first repeated `factor`
// times and the result then blended down to the window: sharp letters whose
// stems are all as wide. One bilinear sample does both, so a handheld fills
// the screen once and not a larger picture before it. The picture starts the
// texture and may leave the end of it out.
layout(location = 0) in highp vec2 position;
layout(set = 2, binding = 0) uniform sampler2D picture;
layout(set = 3, binding = 0) uniform PresentParams {
    highp vec2 size;
    highp vec2 factor;
    highp vec2 textureSize;
} params;
layout(location = 0) out vec4 outColor;

void main() {
    highp vec2 texel = position * params.size;
    highp vec2 whole = floor(texel);
    highp vec2 fromCenter = texel - whole - 0.5;
    // Within this of its middle a pixel is all one colour.
    highp vec2 flatPart = 0.5 - 0.5 / params.factor;
    highp vec2 blend = (fromCenter - clamp(fromCenter, -flatPart, flatPart)) * params.factor + 0.5;
    outColor = vec4(texture(picture, min(whole + blend, params.size - 0.5) / params.textureSize).rgb, 1.0);
}
