"""Mural 4 teacher data (D-68): SD-Turbo draws "pixel art of <prompt>" for a very diverse prompt list; images are
kept as 160 px PNGs (later shrunk to 128 px and mapped to Mural 4's palette by prep.py).

  uv run --group teacher python -m spritesheet.mural4.teacher --n 6000 [--eval]

Prompts are combinatorial (subject x place x time/weather x mood) from wide lists covering nature, animals, cities,
interiors, food, space, fantasy, vehicles, people, objects and abstract scenes, so the caption set is diverse by
construction. --eval writes the fixed 1,000-prompt held-out set (seed 999, never trained on) instead of images.
Outputs: data/raw/mural4/teacher/<i>.png, teacher.jsonl ({i, prompt, seed}); eval_prompts.json.
"""
import argparse, json, os, time

import numpy as np

from ..train_v3 import ROOT

OUT = os.path.join(ROOT, "data", "raw", "mural4")

SUBJECTS = {
    "nature": ["a mountain lake", "a waterfall", "a desert canyon", "a volcano", "a glacier", "a tropical beach", "a misty forest",
               "a field of sunflowers", "a bamboo forest", "rolling hills", "a river delta", "a coral reef", "a cave with crystals",
               "an autumn forest", "a cherry blossom tree", "a lone oak tree", "a meadow of wildflowers", "sand dunes",
               "a rocky coastline", "a frozen lake", "a swamp", "a canyon river", "a mossy boulder", "a lavender field",
               "a rice terrace", "a jungle", "a tundra", "an island", "a fjord", "a hot spring"],
    "animals": ["a fox", "a whale", "an owl", "a cat", "a dog", "a horse", "a deer", "a bear", "a wolf", "a tiger",
                "an elephant", "a giraffe", "a penguin", "a koi fish", "a jellyfish", "a butterfly", "a frog", "a rabbit",
                "a hummingbird", "a lion", "a turtle", "an octopus", "a crow", "a flamingo", "a red panda", "a snail",
                "a herd of sheep", "a flock of birds", "a peacock", "a dolphin"],
    "places": ["a castle", "a lighthouse", "a windmill", "a temple", "a pagoda", "a cathedral", "a cottage", "a farmhouse",
               "a city skyline", "a busy street", "a harbour", "a train station", "a bridge", "a market", "a small village",
               "a ruined tower", "a pyramid", "a greenhouse", "a cabin", "a treehouse", "a floating city", "a space station",
               "a neon alley", "a rooftop garden", "a lantern festival", "a carnival", "a mosque", "a log cabin", "a ferris wheel",
               "a diner"],
    "interiors": ["a cozy library", "a kitchen", "a bedroom", "a cafe", "a classroom", "a wizard's study", "a greenhouse interior",
                  "an art studio", "a train carriage", "a throne room", "a bakery", "a bathroom", "a laboratory", "an attic",
                  "a museum hall", "a living room with a fireplace", "a bookshop", "a ramen shop", "a workshop", "an aquarium"],
    "objects": ["a bowl of ramen", "a cup of coffee", "a vase of flowers", "a stack of books", "a guitar", "a bicycle",
                "a vintage car", "a sailing ship", "a hot air balloon", "a steam train", "a rocket", "a pocket watch",
                "a teapot", "a bowl of fruit", "a birthday cake", "a lantern", "a typewriter", "a potted plant", "a sushi platter",
                "a treasure chest", "a pizza", "a robot", "a crown", "a sword", "a candle", "a submarine", "a camera", "a globe",
                "a crystal ball", "an umbrella"],
    "people": ["a knight", "a wizard", "an astronaut", "a fisherman", "a dancer", "a samurai", "a pirate", "a farmer",
               "a child flying a kite", "a girl reading", "an old man", "a chef", "a musician", "a painter at an easel",
               "a couple walking", "a skateboarder", "a diver", "a mountain climber", "a queen", "a detective"],
    "fantasy": ["a dragon", "a phoenix", "a unicorn", "a giant mushroom forest", "a floating island", "a crystal palace",
                "a sea serpent", "a fairy", "a golem", "a magic portal", "a haunted house", "a witch's hut", "a griffin",
                "an enchanted forest", "a dragon's lair"],
    "space": ["a ringed planet", "a nebula", "the moon", "a galaxy", "a comet", "an alien desert", "a starship",
              "a black hole", "mars", "an alien city"],
    "abstract": ["geometric shapes", "a swirling pattern", "colourful stripes", "a mosaic of tiles", "waves of colour",
                 "concentric circles", "a kaleidoscope", "a maze"],
}
PLACE = ["", "", "", "in a forest", "by the sea", "in the mountains", "in the city", "in the desert", "in the snow",
         "on a hill", "by a river", "in a garden", "underwater", "in space", "in a field", "on a cliff", "in the rain",
         "on a table", "in a meadow", "on a rooftop", "by a lake", "in the clouds", "in a cave", "on an island"]
TIME = ["", "", "at sunset", "at night", "at dawn", "under the stars", "in the fog", "in autumn", "in winter",
        "in spring", "in summer", "during a storm", "under a full moon", "at golden hour", "on a rainy day", "at noon"]
MOOD = ["", "", "", "", "peaceful", "dramatic", "colourful", "dark", "pastel", "vibrant", "moody", "bright", "cozy",
        "mysterious", "warm", "cold"]
STYLE = ["pixel art", "pixel art", "pixel art painting", "16-bit pixel art", "detailed pixel art", "pixel art landscape"]


def make_prompts(n, seed):
    rng = np.random.default_rng(seed)
    cats = list(SUBJECTS)
    w = np.array([3, 3, 3, 2, 2, 2, 2, 1, 1], float)
    out, seen = [], set()
    while len(out) < n:
        c = cats[rng.choice(len(cats), p=w / w.sum())]
        s = SUBJECTS[c][rng.integers(len(SUBJECTS[c]))]
        pl = PLACE[rng.integers(len(PLACE))] if c not in ("interiors", "abstract", "space") else ""
        tm = TIME[rng.integers(len(TIME))] if c not in ("interiors", "objects", "abstract") else ""
        md = MOOD[rng.integers(len(MOOD))]
        words = " ".join(x for x in [md, s, pl, tm] if x)
        if words in seen:
            continue
        seen.add(words)
        out.append(words)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "teacher"), exist_ok=True)
    if a.eval:
        ev = make_prompts(1000, 999)
        json.dump(ev, open(os.path.join(OUT, "eval_prompts.json"), "w"), indent=0)
        print("eval prompts", len(ev))
        return
    import torch
    from diffusers import AutoPipelineForText2Image
    ev = set(json.load(open(os.path.join(OUT, "eval_prompts.json"))))
    prompts = [p for p in make_prompts(a.n + 2000, 7) if p not in ev][:a.n]
    log = os.path.join(OUT, "teacher.jsonl")
    done = sum(1 for _ in open(log)) if os.path.exists(log) else 0
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16").to("mps")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    pipe.vae.enable_slicing()
    rng = np.random.default_rng(11)
    styles = [STYLE[rng.integers(len(STYLE))] for _ in prompts]
    t0 = time.time()
    with open(log, "a") as f:
        for i in range(done, len(prompts), a.batch):
            ps = prompts[i:i + a.batch]
            g = torch.Generator("cpu").manual_seed(i)
            ims = pipe(prompt=[f"{styles[i + k]} of {p}" for k, p in enumerate(ps)], num_inference_steps=1,
                       guidance_scale=0.0, height=512, width=512, generator=g).images
            for k, (p, im) in enumerate(zip(ps, ims)):
                im.resize((160, 160), resample=3).save(os.path.join(OUT, "teacher", f"{i + k}.png"))
                f.write(json.dumps({"i": i + k, "prompt": p, "style": styles[i + k], "seed": i}) + "\n")
            f.flush()
            if (i // a.batch) % 50 == 0:
                print(f"{i + len(ps)}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
    print("done", len(prompts), flush=True)


if __name__ == "__main__":
    main()
