// The bundled MinGW libstdc++ exports bad_array_new_length but not
// this out-of-line libstdc++ helper used by newer allocator headers.
#include <new>
namespace std {
[[noreturn]] void __throw_bad_array_new_length()
{
    throw bad_array_new_length();
}
}
