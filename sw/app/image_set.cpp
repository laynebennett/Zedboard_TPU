#include "image_set.h"

#include <cstdio>
#include <cstring>

#ifdef ZEDBOARD
#include <ff.h>
#else
#include <fstream>
#include <string>
#endif

namespace {

//TPU_SET.BIN layout (make_image_set.py): a 512-byte header, then count records of record_bytes
const uint32_t HEADER_BYTES = 512;
const uint32_t INPUT_BYTES = 224*224*3;
const uint32_t LOGITS_BYTES = 1001;
const uint32_t RECORD_BYTES = INPUT_BYTES+1536;

uint8_t header[HEADER_BYTES] __attribute__((aligned(64)));
uint8_t record[RECORD_BYTES] __attribute__((aligned(64)));
uint32_t count, input_off, logits_off, label_off;

uint32_t u32(const uint8_t* p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

//checks the header just read; the set must match this program's sizes
uint32_t parse_header() {
    if (std::memcmp(header, "TPUSET01", 8) != 0) {
        std::printf("  TPU_SET.BIN has no TPUSET01 header\n");
        return 0;
    }
    count = u32(header+8);
    if (u32(header+12) != RECORD_BYTES || u32(header+16) != INPUT_BYTES || u32(header+20) != LOGITS_BYTES) {
        std::printf("  TPU_SET.BIN record sizes do not match this program\n");
        return 0;
    }
    input_off = u32(header+24);
    logits_off = u32(header+28);
    label_off = u32(header+32);
    return count;
}

void fill(image_record* r) {
    r->input = record+input_off;
    r->logits = (const int8_t*)(record+logits_off);
    r->label = (int32_t)u32(record+label_off);
    r->tflite_top1 = (int32_t)u32(record+label_off+4);
}

#ifdef ZEDBOARD
FATFS fatfs;
FIL file;

bool read_at(uint32_t off, uint8_t* dst, uint32_t n) {
    UINT got = 0;
    return f_lseek(&file, (FSIZE_t)off) == FR_OK && f_read(&file, dst, n, &got) == FR_OK && got == n;
}
#else
std::ifstream file;

bool read_at(uint32_t off, uint8_t* dst, uint32_t n) {
    file.clear();
    file.seekg(off);
    file.read((char*)dst, n);
    return (uint32_t)file.gcount() == n;
}
#endif

}

uint32_t image_set_open() {
#ifdef ZEDBOARD
    FRESULT r = f_mount(&fatfs, "/", 1);
    if (r != FR_OK) {
        std::printf("  no sd card (f_mount error %d): copy TPU_SET.BIN to a FAT32 card and insert it\n", (int)r);
        return 0;
    }
    r = f_open(&file, "/TPU_SET.BIN", FA_READ);
    if (r != FR_OK) {
        std::printf("  TPU_SET.BIN not found on the sd card (f_open error %d)\n", (int)r);
        return 0;
    }
#else
    const char* const prefixes[] = {"", "../", "../../"};
    const std::string rel = "model/datasets/imagenette_set/TPU_SET.BIN";
    for (const char* p : prefixes) {
        file.close();
        file.clear();
        file.open(std::string(p)+rel, std::ios::binary);
        if (file) {
            break;
        }
    }
    if (!file) {
        std::printf("  %s not found (make it with model/scripts/make_image_set.py)\n", rel.c_str());
        return 0;
    }
#endif
    if (!read_at(0, header, HEADER_BYTES)) {
        std::printf("  cannot read the TPU_SET.BIN header\n");
        return 0;
    }
    return parse_header();
}

bool image_set_read(uint32_t n, image_record* r) {
    if (n >= count || !read_at(HEADER_BYTES+n*RECORD_BYTES, record, RECORD_BYTES)) {
        return false;
    }
    fill(r);
    return true;
}
