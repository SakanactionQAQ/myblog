---
title: '图像的二维傅里叶变换'
pubdate: 2026-12-25
category: '计算机视觉'
---

## 从线性代数的角度看图像

从线性数学的角度来看图像，一个 $M\times N$ 大小的图像对应一个 $M\times N$ 维的实线性空间。

对于这个线性空间，有两种基变换来描述：

* 像素基 $B_{ij}$ ：$B_{ij}$ 中只有 $(i, j)$ 位置像素值为 $1$ ，其余为 $0$ ，相当于每个位置的单位冲激函数
* 傅里叶基 $F_{ij}$ ：描述了特定方向上的图像的变换频率与强度

从线性代数的角度，对于图像做线性展开，应该是先有傅里叶逆变换，再有正变换
### 图像傅里叶变换

首先回顾一般的连续函数傅里叶变换,，函数的傅里叶变换相当于求函数在傅里叶基上的投影：

$$
\hat{f}(\omega) = \int_{-\infty}^{+\infty}f(x)e^{-i\omega x}\mathrm{d}x
$$
由于 $\delta(x) = \frac{1}{2\pi}\int_{-\infty}^{+\infty}e^{i\omega x}\mathrm{d}\omega$
$$
\begin{split}
\hat{f}(\omega) & = \int_{-\infty}^{+\infty}\hat{f}(\omega')\delta(\omega - \omega')\mathrm{d}\omega' \\
& = \int_{-\infty}^{+\infty}\hat{f}(\omega')\delta(\omega' - \omega)\mathrm{d}\omega' \\
& = \int_{-\infty}^{+\infty}\hat{f}(\omega')\frac{1}{2\pi}\int_{-\infty}^{+\infty}e^{ix(\omega' -\omega)}\mathrm{d}x \, \mathrm{d}\omega' \\
& = \int_{-\infty}^{+\infty}\frac{1}{2\pi}\int_{-\infty}^{+\infty}\hat{f}(\omega')e^{ix\omega'}\mathrm{d}\omega' \, e^{-i\omega x}\mathrm{d}x
\end{split}
$$

则 $f(x) = \frac{1}{2\pi}\int_{-\infty}^{+\infty}\hat{f}(\omega')e^{ix\omega'}\mathrm{d}\omega'$ 

卷积定理：$F[f*h](\omega) = \hat{f}(\omega)\hat{h}(\omega)$ 

证明：

$$
\begin{split}
F[f*h](\omega) & = \int_{-\infty}^{+\infty} f*h(x) e^{-i\omega x}\mathrm{d}x \\
& = \int_{-\infty}^{+\infty}\int_{-\infty}^{+\infty}f(t)h(x-t)\mathrm{d}t\,e^{-i\omega x}\mathrm{d}x \\
& = \int_{-\infty}^{+\infty}\int_{-\infty}^{+\infty}f(t)h(x-t)e^{-i\omega (x-t)}e^{-i\omega t}\mathrm{d}t\,\mathrm{d}x \\
& = \int_{-\infty}^{+\infty}\int_{-\infty}^{+\infty}f(v)h(u)e^{-i\omega u}e^{-i\omega v}\left|\frac{\partial(x, t)}{\partial(u, v)}\right| \mathrm{d}u\,\mathrm{d}v \quad(u = x-t, v = t) \\
& = \int_{-\infty}^{+\infty}f(v)e^{-i\omega v}\mathrm{d}v\int_{-\infty}^{+\infty}h(u)e^{-i\omega u}\mathrm{d}u \\
& = \hat{f}(\omega)\hat{h}(\omega)
\end{split}
$$

对于一维图像的离散傅里叶变换（DFT）:

$$
X(k) = \sum_n x(n)e^{-\frac{i2\pi kn}{N}} \quad k = 0,1, \cdots, N
$$
可以用一个线性算子来表示：

$$
X = B\mathbf{x}
$$

其中 $B(k, n) = e^{-\frac{i2\pi kn}{N}}$ 

二维傅里叶基 $B_{k,l}(x, y) = e^{\frac{i2\pi kx}{N} + \frac{i2\pi ly}{N}}$ 

$$
\begin{split}
F(k, l) & = \sum_{m,n}f(m,n)e^{-i\left(\frac{2\pi km}{N} + \frac{2\pi ln}{N}\right)} \\
f(m, n) & = \sum_{k.l}F(k,l)e^{i\left(\frac{2\pi km}{N} + \frac{2\pi ln}{N}\right)}
\end{split}
$$

二维傅里叶变换的卷积定理：

$$
\begin{split}
F[f*h] & = \sum_{m,n}f*h(m,n)e^{-i\left(\frac{2\pi km}{N} + \frac{2\pi ln}{N}\right)} \\
& = \sum_{m,n} \sum_{u,v}f(u, v)h(m-u, n-v)e^{-i\left(\frac{2\pi km}{N} + \frac{2\pi ln}{N}\right)} \\
& = \sum_{m,n} \sum_{u,v}f(u, v)h(m-u, n-v)e^{-i\left[\frac{2\pi k(m-u)}{N} + \frac{2\pi l(n-v)}{N}\right]}e^{-i\left[\frac{2\pi ku}{N} + \frac{2\pi lv}{N}\right]} \\
& = F[f]F[h]
\end{split}
$$

### 傅里叶谱特征

1. 平移变换：图像位置的变换不会影响幅度谱，只影响频率谱
2. 规模变换：相同图片变大，幅度谱的分布会项中心的更低频处聚拢，相位谱会更加密集
3. 方向性：幅度谱的分布的方向性与图片的延展方向垂直
