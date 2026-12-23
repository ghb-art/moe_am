/* Suppress the released CPUInfer's per-GEMM message when it uses its BF16 fallback. */
#include <stdarg.h>
#include <string.h>

extern int __vprintf_chk(int, const char *, va_list);

int __printf_chk(int flag, const char *format, ...) {
    va_list args;
    va_start(args, format);
    if (strcmp(format, "case:%d") == 0) {
        va_list copy;
        va_copy(copy, args);
        const int type = va_arg(copy, int);
        va_end(copy);
        if (type == 30) {
            va_end(args);
            return 0;
        }
    }
    const int written = __vprintf_chk(flag, format, args);
    va_end(args);
    return written;
}
