# Sulphur Prompt Enhancer

[简体中文](README.md) · English

## About

Schedule shot prompts by frame count against a shared scene description. An optional vision API can expand prompts from reference images.

**Features**

- One global prompt with up to four segment prompts
- Individual segment lengths with `length_1` through `length_4`
- Optional image and video descriptions from a vision API

<a name="catalog"></a>

[Browse all 7 nodes and wiring diagrams](docs-en/nodes.md)

## Upgrading a private inference service

A node's `api_base_url` alone no longer authorizes access to a private service. An administrator must set one of the following variables in the ComfyUI service environment and restart ComfyUI. Replace the example with an approved endpoint.

**Server default**. Leave the node's `api_base_url` empty to use this URL.

```sh
export SULPHUR_API_BASE_URL="https://inference.example.local:8443/v1"
```

**Node-selected URL**. Allow the host and port on the server. Use commas to separate multiple entries. Enter the full URL, such as `https://inference.example.local:8443/v1`, in the node.

```sh
export SULPHUR_ALLOWED_HOSTS="inference.example.local:8443"
```

Only approve trusted services. Use HTTPS and manage credentials separately on the server. Model discovery and inference both check the destination.

## Examples

<details>
<summary>Time shot prompts by frame count</summary>

1. Write a shared scene description.
2. Add a prompt for each shot.
3. Set each shot’s frame count.
4. Encode the timeline for sampling.

Nodes · [Sulphur Prompt Relay Encode (Timeline, Dynamic)](docs-en/ports-01.md#node-5)

![Time shot prompts by frame count (Chinese diagram)](docs-cn/art/workflow.svg)

![Sulphur Prompt Relay Encode (Timeline, Dynamic) wiring diagram](docs-cn/art/node-005.svg)

</details>

<details>
<summary>Resize to a target pixel count</summary>

Use `Calculate Exact` mode with a square image, a target of `65536` pixels, and alignment to multiples of `32`.

Example node · [Sulphur LTX Resolution Adapter](docs-en/ports-01.md#node-3)

![Resize to a target pixel count](docs-cn/art/node-003.svg)

</details>

## ComfyUI workflow

[Resize to a target pixel count · API JSON](https://github.com/allenflux/comfyui-workflow-checks/blob/main/workflows/095-ltx-resolution.json)

The preview should measure `256 × 256` pixels.

<a name="install"></a>

## Installation

Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and `comfy-cli`, then configure the CLI to use the registry that hosts this version.

```bash
comfy node install comfyui-sulphur-prompt-enhancer-offline@1.0.4 --mode local --no-deps --exit-on-fail
```

`--no-deps` skips dependency installation. The package uses the libraries in the image and the bundle. Restart ComfyUI, double-click the canvas and search for `Sulphur Prompt Relay Encode (Timeline, Dynamic)`.

Reference environment · Linux x86_64 · Python 3.12 · ComfyUI 0.48.1

---

[Packaging](PACKAGING.md) · [Original documentation](README.md#original)
