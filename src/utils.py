# src/utils.py

import os
import time
import argparse
import imageio
import torch
import torch.multiprocessing as mp

# ---------------- DEBUG UTILITIES ---------------- #

def interact(local=None):
    import rlcompleter, readline, code
    if local is None:
        local = dict(globals(), **locals())
    readline.parse_and_bind("tab: complete")
    code.interact(local=local)

def set_trace(local=None):
    import pdb, rlcompleter, readline
    if local is None:
        local = dict(globals(), **locals())
    pdb.Pdb.complete = rlcompleter.Completer(local).complete
    pdb.set_trace()

# ---------------- TIMER ---------------- #

class Timer:
    def __init__(self):
        self.acc = 0
        self.tic()

    def tic(self):
        self.t0 = time.time()

    def toc(self):
        return time.time() - self.t0

    def hold(self):
        self.acc += self.toc()

    def release(self):
        val = self.acc
        self.acc = 0
        return val

    def reset(self):
        self.acc = 0

# ---------------- ARG PARSER HELPERS ---------------- #

def str2bool(val):
    if isinstance(val, bool):
        return val
    if val.lower() in ('true', '1'):
        return True
    if val.lower() in ('false', '0'):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected")

def int2str(val):
    return str(val)

# ---------------- MULTI-PROCESS IMAGE SAVER ---------------- #

class MultiSaver():
    def __init__(self, result_dir=None):
        self.queue = None
        self.process = None
        self.result_dir = result_dir

    def begin_background(self):
        self.queue = mp.Queue()

        def worker(queue):
            while True:
                img, name = queue.get()
                if name is None:
                    break
                imageio.imwrite(name, img)

        cpu_count = max(1, mp.cpu_count() // 2)
        self.process = [mp.Process(target=worker, args=(self.queue,)) for _ in range(cpu_count)]
        for p in self.process:
            p.start()

    def save_image(self, output, save_names, result_dir=None):
        result_dir = self.result_dir if result_dir is None else result_dir
        os.makedirs(result_dir, exist_ok=True)

        if self.queue is None:
            self.begin_background()

        if output.ndim == 3:
            output = output.unsqueeze(0)

        for out, name in zip(output, save_names):
            img = out.clamp(0, 255).permute(1,2,0).byte().cpu().numpy()
            path = os.path.join(result_dir, name + ".png")
            self.queue.put((img, path))

    def end_background(self):
        if self.queue is None:
            return
        for _ in self.process:
            self.queue.put((None, None))

    def join_background(self):
        if self.queue is None:
            return
        for p in self.process:
            p.join()
        self.queue = None

# ---------------- CONFIG MAPPING ---------------- #

class Map(dict):
    def __getattr__(self, key):
        return self.get(key)

    def __setattr__(self, key, val):
        self[key] = val

    def toDict(self):
        return dict(self)
