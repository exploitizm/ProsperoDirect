// See copies.c.
#pragma once
#include "pdirect/nvn2.h"
extern PdirectNvn2 *copies_adapter;                         // the one at work, for the host test; NULL: none
int copies_run(PdirectDevice *d, char *error, size_t size); // 0: all right; else error says what is wrong
