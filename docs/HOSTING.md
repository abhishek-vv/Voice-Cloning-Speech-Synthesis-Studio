# Running it every time, and keeping it live

## A. Run it every time

| Where | Command | Real cloning? |
|---|---|---|
| **Google Colab** (works on any PC) | Open `notebooks/Launch_Studio_Colab.ipynb`, set a T4 GPU, set `ACCEPT_LICENSE = True`, **Runtime ▸ Run all**, open the `gradio.live` link | Yes |
| **Your computer** | `python run.py` (or double-click `run_windows.bat`, or `./run.sh`) | Demo only, unless you have an NVIDIA GPU: `python run.py --real` |

`run.py` installs missing packages with `python -m pip` (works even when the `pip` command is blocked), starts the app and opens your browser. Everything after it is passed to `app.py`, e.g. `python run.py --auth me:secret`.

Note: if Windows reports an "Application Control policy" error on `.dll`/`.pyd` files, that PC forbids the libraries and only Colab (or another PC) will work.

## B. Why not Vercel?

Vercel is excellent for websites, but it cannot run this project's brain:

* Vercel runs short-lived **serverless functions**: no GPU, strict size limits (a few hundred MB per function) and time limits. PyTorch plus the ~2 GB XTTS-v2 model do not fit, and a GPU is needed for usable speed.
* Gradio needs a long-running Python server (queues, websockets, temporary files). Serverless functions are not built for that.

## C. What you can use instead

| Option | Always on? | Real cloning? | Cost | Effort |
|---|---|---|---|---|
| Hugging Face Space, free CPU | yes (sleeps when idle) | no: demo mode | free | lowest |
| Hugging Face Space with GPU hardware | yes | yes | paid per hour (check current pricing) | low |
| Serverless GPU (Modal, Replicate, RunPod serverless, etc.) | yes, pay per use | yes | per second of GPU | medium (needs a small wrapper) |
| Rented GPU server (RunPod, Lambda, a cloud VM) running `python app.py --host 0.0.0.0` | yes | yes | paid per hour | medium |
| Your own PC with an NVIDIA GPU | while it's on | yes | free | low, but not public without tunnelling |

### Hugging Face Space (recommended starting point)
```bash
python deploy/make_space.py               # demo Space (free CPU)
python deploy/make_space.py --real        # real cloning (choose GPU hardware)
```
1. Create a Space on huggingface.co, SDK **Gradio**.
2. Upload the generated `hf_space/` folder's contents (or `git push` them).
3. For real cloning, add in Settings ▸ Variables and secrets: `VCSTUDIO_ACCEPT_CPML=1`, `VCSTUDIO_AUTH=user:password`, `VCSTUDIO_WATERMARK_KEY=<long random secret>`.

The real-cloning variant needs a GPU Space and downloads the 1.9 GB model on first start.

### "Vercel-style" look: Vercel front end + GPU back end
You can host a custom web page on Vercel that calls a Gradio app running elsewhere (a Space or GPU server) through the `@gradio/client` JavaScript package. This keeps the Vercel domain and deployment flow, but you still need the GPU back end from the table above. It is a separate front-end project; the Gradio UI here is the quicker route.

## D. Before you make it public: read this
* Anyone who can open the link can clone **any** voice they upload. The consent checkbox is only a self-declaration. Use `--auth` / `VCSTUDIO_AUTH`, or keep the Space private.
* XTTS-v2 weights are **non-commercial**: no ads, subscriptions or paid access.
* Free hosting is shared and may be slow or sleep. Real cloning on CPU takes minutes per sentence.
* Keep the watermark key secret and set it as an environment variable on the host, so it stays the same after restarts (otherwise old files cannot be verified).
