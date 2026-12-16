// The thread pool of party.numpy under jobs of changing piece counts, as fast as they go: a piece
// that is lost or done twice shows as a wrong count, or as a run that never ends. (Until this test
// a helper that came late to one job could take a piece of the next that was not there.)
//
//     cc -dynamiclib -framework Accelerate party/numpy/_front.s -o /tmp/pool.dylib
//     cc tests/numpy/pool.c -o /tmp/pool && /tmp/pool /tmp/pool.dylib 2000000
#include <stdio.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
static _Atomic long seen[64]; static volatile int spin;
void piece(void*j,long first,long count){ for(long i=first;i<first+count;i++) atomic_fetch_add(&seen[i],1); for(int i=0;i<spin;i++) __asm__("nop"); }
int main(int c,char**v){ void*h=dlopen(v[1],RTLD_NOW); if(!h){puts(dlerror());return 1;} void(*share)(void*,void*,long,long)=dlsym(h,"pk_share"); void(*pool)()=dlsym(h,"pyx__pool"); long bad=0,N=atol(v[2]);
  extern int pthread_create(); long*P=dlsym(h,"pk_pool"); 
  void*(*w)(void*)=dlsym(h,"pk_worker"); extern void*dispatch_semaphore_create(long); void*t;
  for(int i=0;i<3;i++){ long*line=(long*)((char*)P+128+i*64); line[0]=0; line[1]=(long)dispatch_semaphore_create(0); pthread_create(&t,0,w,line);} P[11]=3; P[13]=1;
  for(long k=0;k<N;k++){ int n=2+rand()%40; spin=rand()%60; for(int i=0;i<64;i++) seen[i]=0; share(piece,0,n,1+rand()%2); for(int i=0;i<n;i++) if(seen[i]!=1) bad++; if(rand()%4096==0) usleep(rand()%400);} printf("%ld jobs, %ld pieces wrong\n",N,bad); }
