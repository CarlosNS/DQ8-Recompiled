// The menu's pictures and font, compiled into the program (CMakeLists.txt).
#include "game_menu_screen.h"

#include "raylib.h"

#include <cstring>

#define DQ8_EMBEDDED(name)                                                                                             \
    extern const unsigned char name[];                                                                                 \
    extern const unsigned int name##_size;
DQ8_EMBEDDED(kMenuFontFile)
DQ8_EMBEDDED(kMenuSprites)
DQ8_EMBEDDED(kMenuSheet)
DQ8_EMBEDDED(kMenuMap)
DQ8_EMBEDDED(kMenuLeather)
#undef DQ8_EMBEDDED

namespace dq8 {

MenuImage loadMenuArt(MenuArt art) {
    const unsigned char *data = kMenuSprites;
    unsigned int size = kMenuSprites_size;
    switch (art) {
    case MenuArt::Sprites: break;
    case MenuArt::Sheet: data = kMenuSheet, size = kMenuSheet_size; break;
    case MenuArt::Map: data = kMenuMap, size = kMenuMap_size; break;
    case MenuArt::Leather: data = kMenuLeather, size = kMenuLeather_size; break;
    }
    MenuImage result;
    // raylib reads it without a window, so the GPU renderer's menu can use it too.
    Image image = LoadImageFromMemory(".png", data, static_cast<int>(size));
    if (image.data == nullptr)
        return result;
    ImageFormat(&image, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
    result.width = image.width;
    result.height = image.height;
    result.rgba.resize(static_cast<size_t>(image.width) * image.height * 4u);
    std::memcpy(result.rgba.data(), image.data, result.rgba.size());
    UnloadImage(image);
    return result;
}

const unsigned char *menuFont(int &size) {
    size = static_cast<int>(kMenuFontFile_size);
    return kMenuFontFile;
}

} // namespace dq8
