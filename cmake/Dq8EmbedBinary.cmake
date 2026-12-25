# Wraps any file as a byte array in a generated C++ source.
# Run in script mode; expects INPUT, OUTPUT and SYMBOL. The array is defined
# with external linkage, as `extern const unsigned char SYMBOL[]` plus
# `extern const unsigned int SYMBOL_size`.

if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED SYMBOL)
    message(FATAL_ERROR "Dq8EmbedBinary.cmake requires INPUT, OUTPUT and SYMBOL")
endif()

file(SIZE "${INPUT}" SIZE)
if(SIZE EQUAL 0)
    message(FATAL_ERROR "Dq8EmbedBinary.cmake: ${INPUT} is empty")
endif()

get_filename_component(INPUT_NAME "${INPUT}" NAME)
file(WRITE "${OUTPUT}"
    "// Generated from ${INPUT_NAME}. Do not edit.\n"
    "extern const unsigned char ${SYMBOL}[] = {\n")

# In pieces of 4 KiB, a line each: cutting them out of the whole file's digits
# takes minutes for a megabyte, as CMake walks the string from its start.
set(OFFSET 0)
while(OFFSET LESS SIZE)
    file(READ "${INPUT}" PIECE OFFSET ${OFFSET} LIMIT 4096 HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," PIECE "${PIECE}")
    file(APPEND "${OUTPUT}" "    ${PIECE}\n")
    math(EXPR OFFSET "${OFFSET} + 4096")
endwhile()

file(APPEND "${OUTPUT}"
    "};\n"
    "extern const unsigned int ${SYMBOL}_size = ${SIZE}u;\n")
