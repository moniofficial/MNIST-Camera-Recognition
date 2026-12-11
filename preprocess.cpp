#include <stdint.h>
// RGB packed as 0x00RRGGBB; dark digit on bright background.
void preprocess(const uint32_t in[320*240], uint8_t out[784], uint8_t threshold) {
#pragma HLS INTERFACE m_axi port=in offset=slave bundle=gmem0 depth=76800
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem1 depth=784
#pragma HLS INTERFACE s_axilite port=in bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=threshold bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
 static uint8_t mask[240][320];
#pragma HLS BIND_STORAGE variable=mask type=ram_2p impl=bram
 int x0=320,y0=240,x1=-1,y1=-1;
 for(int y=0;y<240;y++) for(int x=0;x<320;x++) {
#pragma HLS PIPELINE II=1
 uint32_t p=in[y*320+x]; unsigned g=(77*((p>>16)&255)+150*((p>>8)&255)+29*(p&255))>>8;
 uint8_t v=g<threshold?255:0; mask[y][x]=v;
 if(v){if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;}
 }
 int w=x1-x0+1,h=y1-y0+1,m=w>h?w:h;
 int dw=m>0?(20*w+m/2)/m:0,dh=m>0?(20*h+m/2)/m:0;
 if(dw<1)dw=1;if(dh<1)dh=1;
 int ox=(28-dw)/2,oy=(28-dh)/2;
 for(int y=0;y<28;y++)for(int x=0;x<28;x++){
 uint8_t v=0;if(m>0&&x>=ox&&x<ox+dw&&y>=oy&&y<oy+dh)v=mask[y0+(y-oy)*h/dh][x0+(x-ox)*w/dw];out[y*28+x]=v;
 }
}
