CC      := gcc
NVCC    := nvcc

CFLAGS  := -O4 -std=c11 -Wall -Wextra -I.
NVFLAGS := -O4 -lineinfo -I.
LDLIBS  := -lm

CPU_EXE := clahe_cpu
GPU_EXE := clahe_gpu

CPU_OBJS := main.o clahe.o clahe_seq.o
GPU_OBJS := main.o clahe.o clahe_cuda.o

.PHONY: all cpu gpu clean

all: cpu gpu

cpu: $(CPU_EXE)
gpu: $(GPU_EXE)

$(CPU_EXE): $(CPU_OBJS)
	$(CC) $^ -o $@ $(LDLIBS)

$(GPU_EXE): $(GPU_OBJS)
	$(NVCC) $^ -o $@ $(LDLIBS)

%.o: %.c clahe.h
	$(CC) $(CFLAGS) -c $< -o $@

clahe_cuda.o: clahe.cu clahe.h
	$(NVCC) $(NVFLAGS) -c clahe.cu -o clahe_cuda.o

clean:
	rm -f *.o $(CPU_EXE) $(GPU_EXE)
	rm -rf Outputs
