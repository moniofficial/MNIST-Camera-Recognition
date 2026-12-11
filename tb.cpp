#include <stdint.h>
#include <cassert>
#include <cstdio>
void preprocess(const uint32_t*,uint8_t*,uint8_t);
int main(){static uint32_t a[76800];uint8_t b[784];for(auto &p:a)p=0xffffff;preprocess(a,b,128);for(auto v:b)assert(v==0);for(int y=80;y<160;y++)for(int x=150;x<170;x++)a[y*320+x]=0;preprocess(a,b,128);int n=0;for(auto v:b)n+=v==255;assert(n==100);puts("PASS");}
