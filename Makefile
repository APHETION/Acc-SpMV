#compilers
CC=nvcc

#GLOBAL_PARAMETERS
MAT_VAL_TYPE = double

NVCC_FLAGS = -O3 -w -arch=compute_89 -code=sm_89 -gencode=arch=compute_89,code=sm_89

#ENVIRONMENT_PARAMETERS
CUDA_INSTALL_PATH = /root/cuda12.8

#includes
CUDA_INCLUDES = -I$(CUDA_INSTALL_PATH)/include -I/root/cuda-samples-12.8/Common

CUDA_LIBS = -L$(CUDA_INSTALL_PATH)/lib64  -lcudart -lcusparse
LIBS = $(CUDA_LIBS)

#options
OPTIONS = -Xcompiler -fopenmp -O3 #-std=c99

make:
	$(CC) $(NVCC_FLAGS) -lineinfo Acc-SpMV.cu -o spmv  $(CUDA_INCLUDES) $(LIBS) $(OPTIONS) -D MAT_VAL_TYPE=$(MAT_VAL_TYPE)

	nvcc -std=c++17 -O3 -arch=sm_89 reorder.cu -o reorder -lcusparse -Xcompiler "-pthread -Wno-deprecated-declarations"
