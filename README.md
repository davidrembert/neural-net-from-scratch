# Neural Net from Scratch

A neural network that recognizes handwritten digits, built from raw Python and NumPy. No PyTorch, no TensorFlow. I wrote the autograd engine, the layers, the loss and the training loop myself.

**98.01% accuracy on the MNIST test set**, 10,000 images the network had never seen. I measured it once, after everything else was decided.

**[Try it yourself](https://davidrembert.github.io/neural-net-from-scratch/)**: draw a digit and watch the network guess it, right in your browser.

[![Drawing a 3 and watching the network recognize it](demo.gif)](https://davidrembert.github.io/neural-net-from-scratch/)

## Why I built this

Before this project I knew that AI is somehow based on probabilities, but I had no idea how a network actually learns. I didn't want to call an API and say "recognize this". I wanted to understand what happens underneath, so I built it from zero.

## How it works

I built the engine twice.

**1. Value engine** (`engine.py`, `nn.py`): every single number is an object that remembers how it was calculated. Going backwards through that graph gives the gradient of every weight. This is where I understood backpropagation, but it is far too slow for images.

**2. Tensor engine** (`tensor.py`, `nn_tensor.py`): the same idea, but every object is a whole matrix.

| One training step (784 → 32 → 10, 32 images) | Time |
|---|---|
| Value engine | 8.35 s |
| Tensor engine | 0.167 ms |
| **Speedup** | **about 50,000x** |

The final network is 784 → 256 → 128 → 10 with ReLU, 235,146 parameters in total. It trains with softmax cross-entropy and mini-batches of 64 for 15 epochs, which takes a few seconds on my MacBook Air.

![Learning curve](learning_curve.png)

## Are the gradients right?

I checked them in two ways:

- `gradcheck.py` nudges every input a tiny bit and compares the change with my gradient.
- `compare_pytorch.py` runs the same network with the same weights in PyTorch. The biggest difference between any two gradients is around 1e-17, which is just rounding error.

## What it gets wrong

199 of the 10,000 test images. I picked 18 of them to show the two kinds of mistakes:

![Mistakes](mistakes.png)

The first two rows are digits that I could have easily misread too. For some of them I would honestly pick the same number as the network and not the label. The last row is different, those are clearly readable and the network just gets them wrong.

## The bug I liked most

In one run, validation accuracy fell from 97.7% to 86.7% and was back one epoch later. The reason was the last batch: 50,000 images don't divide evenly by 64, so it only had 16 images. A few strange digits in such a small batch can push all the weights in a bad direction, and I measured accuracy right after that step.

To check this, I had the accuracy measured before and after single steps over 12 training runs. The small last batch cost more than 0.5 points in 16 of 84 cases, a normal batch in 0 of 84. Now I drop the incomplete batch, and the big dips are gone.

## What I learned

Backpropagation is simpler than it looks. You remember the connections on the way forward, and on the way back every operation only needs its own small derivative rule. Once that clicked, the rest made sense.

Learning is just nudging. The gradient tells you for every weight whether the loss goes up or down if you move it a little. Do that for all of them, many times, and the network gets better at whatever the loss measures.

The matrices were the hardest part. Which axis is the neurons, which one is the examples, and what has to be transposed on the way back. I had to picture it again every time.

And you have to trust your own abstractions. I always want to know exactly what happens underneath. But if you think every call through down to the last matrix, you never get anywhere. Build a layer, test it, then use it.

What I'm most proud of is that it didn't just memorize the images. It is only numbers and math, and it still reads digits it has never seen.

## Run it

```bash
git clone https://github.com/davidrembert/neural-net-from-scratch.git
cd neural-net-from-scratch
pip install -r requirements.txt
python evaluate.py
```

`evaluate.py` loads my trained parameters and downloads MNIST on the first run. To train the network yourself, run `mnist.py` (this overwrites `params.npz`). `compare_pytorch.py` also needs `pip install torch`.

## Credits

I learned the basics from Andrej Karpathy's [micrograd video](https://www.youtube.com/watch?v=VMj-3S1tku0), and `viz.py` is his. The Tensor engine and everything for MNIST go beyond the video.

I wrote the engines, the networks and the training code myself. An AI tutor explained concepts along the way, and when I was really stuck it gave me hints and helped me debug. For the benchmark, the plots and the PyTorch comparison I leaned on AI a lot more, because they only check the network and aren't part of it.

The demo page was built with AI too: I decided how it should look and work, and AI wrote the code. The network running in it is the one I built and trained myself.
