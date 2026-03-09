CC=nvcc

all: clean run

run: Convolution2D_single Convolution2D_multi Convolution2D_double Convolution2D_padded
	touch single.txt
	touch multi.txt
	touch multi_double.txt
	touch padded.txt
	export CUDA_VISIBLE_DEVICES=0,1,2,3
	./Convolution2D_single > single.txt
	./Convolution2D_multi > multi.txt
	./Convolution2D_double >> multi_double.txt
	./Convolution2D_padded >> padded.txt
	
Convolution2D_single: Convolution2D.cu
	$(CC) -O4 -o Convolution2D_single Convolution2D.cu

Convolution2D_multi: Convolution2D.cu
	$(CC) -O4 -DUSE_MULTI_BLOCK -o Convolution2D_multi Convolution2D.cu

Convolution2D_double: Convolution2D.cu
	$(CC) -O4 -DUSE_MULTI_BLOCK -DUSE_DOUBLE_PRECISION -o Convolution2D_double Convolution2D.cu

Convolution2D_padded: Convolution2D.cu
	$(CC) -O4 -DUSE_DOUBLE_PRECISION -DUSE_MULTI_BLOCK -DUSE_PADDING -o Convolution2D_padded Convolution2D.cu

clean:
	rm -f Convolution2D_single Convolution2D_multi Convolution2D_double Convolution2D_padded