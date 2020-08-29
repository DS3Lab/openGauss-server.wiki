# openGauss-ML

## Real-world scenarios
1. Datasets are usually stored in disk-based database like openGauss (in a single machine).
2. Training ML models in DB (e.g., using MADLib) requires iterative SGD approach.

## Problems
1. SGD requires random data order in each iteration (epoch).
2. The data order of tuples are hard to change, since tuples are usually stored in a specific order (by id, by index, by class label, etc.) as blocks on disk.

4. Problem: It is time-consuming to train ML models (shuffle the data tuples in each iteration) in DB.

## Different SGD approaches
### A1: Fully Shuffle based SGD
#### *Design*
1. Shuffle all the data tuples at the beginning of each iteration. 
2. Perform SGD on the shuffled tuples.

![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/approaches/Fully-shuffle.png)

#### *Performance*
* Convergence: Fast (Standard SGD with theoretical guarantee)
* I/O performance: Low due to random acesssing each tuple.


### A2:  Sliding Window based SGD (Used by Tensorflow)
#### *Design*
1. Randomly select a tuple from a sliding window.
2. The selected tuple in the sliding window is constantly replaced by the following tuple.

![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/approaches/sliding-window.png)
#### *Performance*

* Convergence: No theoretical proof/guarantee on the convergence.
* I/O performance: High (Sequentially scan each tuple)

### A3:  Bismark (Two buffers) based SGD 
Proposed by Feng et al. [Towards a Unified Architecture for in-RDBMS Analytics](https://www.cs.stanford.edu/people/chrismre/papers/bismarck.pdf), SIGMOD 2012
#### *Design*

1. Using two buffers to shuffle tuples, which can obtain partially shuffled tuples.
2. Two buffers: I/O buffer performs reservoir sampling, while Loop buffer iterates on the tuples from previous I/O buffer. 
3. Performs SGD on the tuples from I/O buffer and Loop buffer concurrently.

![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/approaches/Bismarck.png)

#### *Performance*
* Convergence: No theoretical proof/guarantee on the convergence.
* I/O performance: High (I/O buffer can scan each tuple sequentially)


### A4: Single block based SGD

#### *Design*
1.  Randomly read a block into memory and shuffle the tuples in the block.
2.  Perform SGD on the tuples within the block.

#### *Performance*

* Convergence: Could be slow when the data is ordered in a very biased way.
* I/O performance: High (read blocks instead of randomly accessing each tuple).

### A5: Our block based SGD

#### *Design*
1.  Randomly read a few blocks into memory and shuffle the tuples in the blocks.
2.  Perform SGD on the shuffled tuples.

![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/approaches/block-based.png)
#### *Performance*

* Convergence:  Nearly as fast as standard SGD (Theoretical proof/guarantee on the convergence).
* I/O performance: High (read blocks instead of randomly accessing each tuple).

## Experimental setups

### 1. Dataset
Using [Higgs dataset](https://archive.ics.uci.edu/ml/datasets/HIGGS).
* 10M records (tuples), 7.4GB txt, 2.7GB tfrecords
* Dimensions: 28
* Class labels: 0 or 1
* **With biased order**

### 2. ML application
SVM implemented by PyTorch 1.5.
* with fully shuffle based SGD (**fully**)
* with sliding window based SGD (**sliding_window**)
* with Bismarck based SGD (**bismarck**)
* with single block based SGD (**block-b1**)
* with our block based SGD (**block-bn**)

### 3. Parameters
* Batch_size = 10K/5K records 
* Block_size = 40K records (i.e., about 10.9MB tfrecords)
* Block\_num\_in\_buffer = 32
* Buffer_size = 32 * 40K records = 12.5% of dataset
* Learning_rate (LR) = 0.001/0.01

### 4. Environment
* Intel i7-2600 CPU with 4 cores
* 32GB RAM
* 1TB HDD
* Ubuntu 16.04

## Convergence results
### 1. Using large batch size and small LR 
* Batch\_size = 10K records, LR = 0.001:
![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/convergence/higgs-10M-bs10000-lr0.001-blk40000-bn32.png)

### 2. Using small batch size and small LR
* batch\_size = 5K records, LR = 0.001:
![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/convergence/higgs-10M-bs5000-lr0.001-blk40000-bn32.png)

### 3. Using large batch size and large LR
* batch\_size = 10K records, LR = 0.01:
![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/convergence/higgs-10M-bs10000-lr0.01-blk40000-bn32.png)


### 4. Using small batch size and large LR
* batch\_size = 5K records, LR = 0.01:
![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/convergence/higgs-10M-bs5000-lr0.01-blk40000-bn32.png)

### 5. Using 2X buffer size (buffer = 64 blocks, 25% of dataset)
* batch\_size = 10K records, LR = 0.001:
![bs10K](http://www.tcse.cn/~xulijie/wiki-figures/convergence/bs-10000-blks40000-lr0.001-bn64.png)

## I/O performance results
Batch\_size = 10K tuples, LR = 0.001, block\_size = 40K, block\_num = 32

| Approaches | Time (loading one batch when removing cache) |
| :-----| ----: | 
| Sequential_scan|  0.33s on average |
| Fully_shuffle  | Max 70s |
| Sliding_window | 0.38s on average | 
| Single_block | 0.34s on average | 
| Block_based | 0.34s on average |

* Sliding_window needs to invoke `random()` and perform replacement for each tuple.
