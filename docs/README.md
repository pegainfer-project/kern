# Documentation layout

This directory has two different audiences, separated by the build boundary:

```text
docs/
├── site/          Public, maintained documentation built by VitePress
├── .vitepress/    Navigation, theme, and build configuration for site/
└── *.md           Engineering contracts, experiments, and historical records
```

Only `site/` is published. A Markdown file elsewhere in this directory never
appears on the documentation site unless a public page deliberately links to
and explains it.

The files at the root are retained at their existing paths because source,
scripts, and other records refer to them. New public documentation belongs in
`site/`; new implementation notes should live next to the subsystem they
describe when possible.

## Engineering index

The stable, flat paths below are grouped here by purpose.

### Contracts and implementation

- [Manifest format and verifier](manifest.md)
- [Runtime](runtime.md)
- [Serving](serve.md)
- [Protocol between processes](protocol.md)
- [kern inside vLLM: a manifest as vLLM's model](vllm.md)
- [kern inside SGLang: a manifest as SGLang's model](sglang.md)
- [`kern test`](test.md)
- [`kern bench`](bench.md)
- [`kern dump` and `kern replay`](dump.md)
- [Speculative decode](spec-decode.md)
- [Kernel mining](kernel-mining.md)
- [Kernel registry: blob store and index](registry.md)

### Architecture and research

- [Original design exploration](design.md)
- [Schema v4 design](v4-design.md)
- [State pool design (kern-pool)](pool.md)
- [Multi-GPU runtime](multi-gpu.md)
- [Agent workload study](agent-workload.md)

### Project records

A model's own records (its kernel contracts, bring-up and benchmarks) live in
its repository; [Supported models](../README.md#supported-models) lists them.

- [Roadmap](roadmap.md)
- [Lessons](lessons.md)

Qwen3.8's manifests, generators, `kern.toml` targets and bring-up record
moved to kern-qwen38 (`sm103/`). Records here still name them as they were
(`examples/qwen3.8-27b*.json`, `tools/gen_qwen35.py`, `tools/qwen38_*.py`,
`kern test qwen3.8-27b`); [`a0101a6`](https://github.com/pegainfer-project/kern/tree/a0101a6e9df2e0f4f670231fca885f7ea3333ddb)
is the last revision that carried them.

## Local development

Install the documentation dependencies and run its development server:

```sh
cd docs
npm ci
npm run dev
```

The website build includes the documentation after both dependency sets have
been installed:

```sh
cd website
npm ci
npm run build
```

VitePress checks public internal links during the build. The generated files
are written to `website/dist/docs/` and deployed with the rest of the website.
