#include "ggml.h"
#include "ggml-cpu.h"
#include <dlfcn.h>
#include <err.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
int main(int argc,char**argv){
    if(argc<3)return 1;
    ggml_cpu_init();
    void* so=dlopen(argv[1], RTLD_NOW|RTLD_LOCAL);
    if(!so)errx(1,"%s",dlerror());
    ggml_vec_dot_t slow=ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS)->vec_dot;
    ggml_vec_dot_t fast=(ggml_vec_dot_t)dlsym(so,"ggml_vec_dot_iq4_xs_q8_K");
    if(!fast||fast==slow)errx(1,"need distinct kernels");
    int fd=open(argv[2],O_RDONLY);
    if(fd<0)err(1,"model");
    size_t end=502465632ull+142606336;
    const uint8_t *data=mmap(NULL,end,PROT_READ,MAP_PRIVATE,fd,0);
    if(data==MAP_FAILED)err(1,"mmap");
    int k=2048;
    size_t bytes=ggml_row_size(GGML_TYPE_IQ4_XS,k);
    if(bytes!=1088)abort();
    float x[2048],a,b;
    uint8_t* y=malloc(ggml_row_size(GGML_TYPE_Q8_K,k));
    unsigned seed=123;
    for(int j=0;j<262144;j++){
        if(!(j%512)){
            for(int i=0;i<k;i++){
                seed=seed*1664525u+1013904223u;
                x[i]=((int)(seed>>16)-32768)/32768.f;
            }
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x,y,k);
        }
        const void *ptr=data+359859296+j*bytes;
        slow(k,&a,0,ptr,0,y,0,1);
        fast(k,&b,0,ptr,0,y,0,1);
        if(memcmp(&a,&b,4))errx(1,"mismatch at row %d",j);
    }
    printf("%s vs base, all 262144 IQ4_XS gate/up rows bitwise equal\n",argv[1]);
}
