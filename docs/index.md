---
title: "Your continuous diffusion language models need better latents"
permalink: /
layout: single
classes: wide
---

<p class="home-heading"><a href="https://la0ka1.github.io/blogs/" aria-label="Back to Zekai's blogs"><img class="blog-logo" src="{{ '/assets/figures/blog.svg' | relative_url }}" alt="" aria-hidden="true" /> Back to Zekai's blogs</a></p>

<p class="button-row">
<a class="btn btn--success" href="{{ site.github.repository_url }}"><i class="fab fa-github" aria-hidden="true"></i> Code</a>
<a class="btn btn--arxiv" href="https://arxiv.org/abs/2610.01016"><img class="btn-logo" src="{{ '/assets/figures/arxiv.svg' | relative_url }}" alt="" aria-hidden="true" /> arXiv</a>
<a class="btn btn--alpha" href="https://www.alphaxiv.org/abs/2610.01016"><img class="btn-logo" src="{{ '/assets/figures/alphaxiv.svg' | relative_url }}" alt="" aria-hidden="true" /> alphaXiv</a>
<a class="btn btn--hf" href="https://huggingface.co/collections/la0ka1/diffusing-scaled-text-embeddings-6abd7ff3c91fd70bd749c197"><img class="btn-logo" src="{{ '/assets/figures/hf-logo.svg' | relative_url }}" alt="" aria-hidden="true"> Checkpoints</a>
<a class="btn btn--warning" href="https://la0ka1.github.io/files/slides_diffusing_scaled_text_embeddings.pdf"><img class="btn-logo" src="{{ '/assets/figures/slides.svg' | relative_url }}" alt="" aria-hidden="true" /> Slides</a>
</p>

<p class="author-row">
<a class="author-link" href="https://la0ka1.github.io/"><strong>Zekai Zhang</strong></a><sup>1</sup>, <a class="author-link" href="https://yanjinhe.github.io/">Yanjin He</a><sup>1</sup>, <a class="author-link" href="https://xiaoyanzhang1.github.io/">Xiaoyan Zhang</a><sup>1</sup>, <span>Dongdi Zhao</span>,  <span>Di Fu</span>, <a class="author-link" href="https://qingqu.engin.umich.edu/">Qing Qu</a><sup>1</sup> , and <a class="author-link" href="https://sunsmarterjie.github.io/">Yunjie Tian</a>
</p>
<p class="affiliation-row">
<sup>1</sup>University of Michigan
</p>

<p class="tldr-box"><strong>TL;DR.</strong> Representation Autoencoder (RAE) for continuous diffusion language models.</p>

---

<p class="lead-italic"><em>Continuous diffusion language models (DLMs) are latent diffusion on text embeddings.</em></p>

<div class="figure-example">
{% include pipeline.html width="85%" %}

<p>We first use a <label for="encoder">frozen embedding model</label> to map tokens to embeddings, train an MSE denoiser to generate these embeddings, and finally decode them back to tokens.</p>

<!-- <p>A token sequence \(\bm{s}\) becomes a sequence of continuous vectors \(\bm{x}=\mathrm{Emb}(\bm{s})\in\mathbb{R}^{L\times d}\). Early work tried co-trained or simple embeddings (from a lookup table), but later people found that pretrained embeddings improve over them, and we seek their full potential.</p> -->

<p>The design of the latent has been studied extensively by the image diffusion guys.
Here we do the same for text.
We fix the <label for="diffusion">diffusion framework</label> to {% include note.html id="elf" text="ELF" %}, a recent continuous DLM, and change only the <label for="encoder">embedding</label>.</p>
</div>
<div id="note-elf" class="inline-note-body" hidden>

<p><a href="https://github.com/Ugness/ELF-pytorch">ELF</a> runs standard Gaussian diffusion on the embeddings:</p>
$$
\mathcal{L} = \mathbb{E}_{t,\bm{x},\bm{\epsilon}}\Big[\tfrac{1}{(1-t)^2}\,\big\|\bm{x}_\theta(\bm{z}_t,t)-\bm{x}\big\|^2\Big], \qquad \bm{z}_t = t\bm{x}+(1-t)\bm{\epsilon}.
$$
<p>We change only \(\mathrm{Emb}\) and keep everything else as is.</p>

</div>

---
<p class="lead-italic"><em>Advanced embeddings &rarr; better continuous DLMs.</em></p>

<div class="figure-example">
<p>One problem with existing methods is that they use old embedding models like T5.
What about using newer and more advanced embeddings (e.g., <label for="gemma"><span class="model-name">T5-small/base</span> &rarr; <span class="model-name">T5Gemma-1</span> &rarr; <span class="model-name">T5Gemma-2</span></label>)?
We find that the performance consistently improves.</p>
{% include scaling-plot.html %}
<p class="figure-caption"><strong>Same DLM trained on different embeddings.</strong> Lower perplexity at higher entropy is better.</p>

<p>Also, <strong>compatibility matters.</strong>
Plugging in <label for="modernbert">encoder-only or decoder-only embeddings (e.g., BERT or GPT)</label> does not work well here.
One possible reason is that those embeddings are too close to the final LM head and heavily shaped by the cross-entropy (CE) loss, making them less compatible with MSE training.
<!-- Moreover, contrastively tuned embeddings (e.g., for RAG) can be particularly hard to diffuse. -->
</p>
</div>

---
<p class="lead-italic"><em>Another problem is that MSE training is not ‘precise’ enough.</em></p>
<div class="figure-example averaging-example">
{% include embedding-error.html width="36%" mobile_width="320px" %}
<p>Language is <strong>inherently discrete and multimodal</strong>. Several separate words can fit the same position.
Training with MSE, however, leads to <label for="path">mode averaging</label>.
The optimal denoiser predicts the {% include note.html id="mse" text="conditional mean" %}, a weighted combination of the candidate word embeddings, and can incorrectly guide the sampling.</p>
<div id="note-mse" class="inline-note-body" hidden>

<p>The minimizer of \(\mathbb{E}\,\|\bm{x}_\theta(\bm{z}_t,t)-\bm{x}\|^2\) is \(\bm{x}_\theta(\bm{z}_t,t)=\mathbb{E}[\bm{x}\mid\bm{z}_t]\). If the candidate embeddings \(\bm{x}_1,\dots,\bm{x}_k\) have probabilities \(p_1,\dots,p_k\), this is \(\sum_i p_i\bm{x}_i\): a point inside their convex hull.</p>

</div>
</div>

<div class="figure-example">
<p>Such problems show up directly in generated embeddings, where we find that some are far from every possible word for their position.
Those embeddings can still be decoded, but with <label for="confidence">low confidence</label> or to the wrong word, and hurt generation.</p>

{% include generated-sample.html %}
</div>
<p class="figure-caption"><strong>Embedding errors.</strong> Purple tokens are decoded with low confidence, as their generated embeddings lie far from the real embeddings of the decoded tokens.</p>

<!-- <p>A scaled encoder keeps these words far apart, so the combination falls into the empty space between them, and the sampling is guided there.</p> -->

---
<p class="lead-italic"><em>Distilled embeddings are less distinctive and easier to generate.</em></p>
<p>To mitigate such embedding error, we distill the <span class="model-name">T5Gemma-2</span> encoder into a student encoder that learns the teacher decoder's probabilities as soft labels. These carry information about the plausible words of a position, so the student places these words closer and becomes more robust.</p>

<img class="feature-figure" src="{{ '/assets/figures/fig_distill_unified.png' | relative_url }}" alt="The distillation pipeline and its effect on the embeddings of candidate words." width="1377" height="393" style="--width: 70%;" />
<p class="figure-caption"><strong>Our distillation.</strong> The student fits the teacher's decoded probabilities, pulling the embeddings of plausible words closer.</p>


<div class="figure-example">
<p>As a result, the same DLM trained on the student's embeddings <label for="invalid">generates fewer invalid embeddings</label>.</p>

{% include student-comparison.html %}
<p class="figure-caption"><strong>Teacher vs. student.</strong> The student's generated embeddings lie in the region formed by the candidate words.</p>
</div>

---
<p class="lead-italic"><em>Results.</em></p>
<p>On OpenWebText with 1024-token sequences, the student wins at every sampling budget:</p>

<img class="feature-figure" src="{{ '/assets/figures/fig_sampling_abl_side.png' | relative_url }}" alt="Generative perplexity against entropy over sampling settings, for T5Gemma-2 and the student." width="2860" height="1034" style="--width: 90%;" />
<p class="figure-caption"><strong>Sweep of sampling settings.</strong> The student outperforms T5Gemma-2 from 64 to 512 sampling steps.</p>

<!-- <p>The distillation trades discrimination for diffusibility (SST-2 probing drops from 89.4 to 78.1).</p> -->

---
<p class="lead-italic"><em>A bitter lesson and some more thoughts.</em></p>

<p>The setup here (OWT1024, unconditional generation) is analogous to uncond./class-cond. generation on ImageNet for images; while real-world tasks are strongly conditioned and require structured and complex generation, somewhat like text-to-image (T2I) or video generation.
<strong>And similarly, the results here are not guaranteed to transfer to those complex setups, just as many ImageNet results do not transfer to T2I.</strong>
For instance, the improvement of distillation is modest on {% include note.html id="gsm8k" text="GSM8K" %} (a math benchmark).</p>

<div id="note-gsm8k" class="inline-note-body" hidden markdown="1">

GSM8K accuracy (%, mean of 3 seeds)

| Sampling Steps         |   32 |   64 |  128 |  256 |  512 | 1024 |
|:------------------|-----:|-----:|-----:|-----:|-----:|-----:|
| T5Gemma-2 + ELF-B | 23.6 | 28.0 | 31.5 | 33.5 | 35.4 | 35.8 |
| Student + ELF-B   | 25.4 | 29.1 | 33.6 | 34.0 | 36.0 | 36.3 |

</div>

<p>Moreover, do we even need to carve the embedding space?
A recent {% include note.html id="alternatives" text="line of work" %} bypasses this by using one-hot, simplex, or hyperspherical embeddings.
Though these methods mostly have to train with CE loss, their success calls into question the necessity of carving the embeddings.</p>
<div id="note-alternatives" class="inline-note-body" hidden>
  <p><a href="https://arxiv.org/abs/2602.16813">FMLM</a> uses one-hot token representations.
  <a href="https://arxiv.org/abs/2602.12233">Categorical Flow Maps</a> and <a href="https://arxiv.org/abs/2610.13834">Semicat</a> predicts a point on the probability simplex.
  <a href="https://arxiv.org/abs/2604.11748">LangFlow</a> uses vanilla embeddings (via an embedding layer).
  <a href="https://arxiv.org/abs/2610.02665">Sigma</a> learns token embeddings restricted to a unit sphere and scales to 3B/7B.</p>
</div>

So a next step learned from this lesson is to generalize both the embedding and the diffusion framework, to better support scaling and more complex generation.

---
<p class="lead-italic"><em>What's next?</em></p>
<ul>
<li>Scaling to larger models for practical tasks such as QA and reasoning.</li>
<li>Few-step generation: further reduce the embedding error when sampling is not perfect.</li>
<li>Using autoregressive models (e.g. Gemma, Qwen) directly as embedding models.</li>
</ul>

---

### BibTeX

```bibtex
@article{zhang2026scaling,
  title={Scaling and Distilling Text Embeddings for Better Diffusibility},
  author={Zhang, Zekai and Tian, Yunjie and He, Yanjin and Zhang, Xiaoyan and Zhao, Dongdi and Qu, Qing and Fu, Di},
  journal={arXiv preprint arXiv:2610.01016},
  year={2026}
}
```
