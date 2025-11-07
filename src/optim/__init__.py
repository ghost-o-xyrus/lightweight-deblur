# src/optim/__init__.py

import os
import torch
from torch import optim
import torch.optim.lr_scheduler as lrs


class Optimizer:
    """
    Clean training optimizer wrapper.
    Works with AMP and single generator model only.
    """

    def __init__(self, args, model):
        self.args = args
        self.save_dir = os.path.join(args.save_dir, "optim")
        os.makedirs(self.save_dir, exist_ok=True)

        # Pick model parameters (no discriminator anymore)
        params = model.G.parameters()

        # ----- Optimizer -----
        opt = args.optimizer.upper()
        if opt == "SGD":
            self.G = optim.SGD(
                params,
                lr=args.lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
            )
        elif opt == "RMSPROP":
            self.G = optim.RMSprop(
                params,
                lr=args.lr,
                eps=args.epsilon,
                weight_decay=args.weight_decay,
            )
        else:  # default: ADAM
            self.G = optim.Adam(
                params,
                lr=args.lr,
                betas=tuple(args.betas),
                eps=args.epsilon,
                weight_decay=args.weight_decay,
            )

        # ----- Scheduler -----
        if args.scheduler.lower() == "step":
            self.scheduler = lrs.MultiStepLR(
                self.G,
                milestones=args.milestones,
                gamma=args.gamma
            )
            self.scheduler_type = "step"

        elif args.scheduler.lower() == "plateau":
            self.scheduler = lrs.ReduceLROnPlateau(
                self.G,
                mode="min",
                factor=args.gamma,
                patience=10,
            )
            self.scheduler_type = "plateau"

        else:
            self.scheduler = None
            self.scheduler_type = None

        # Load previous checkpoint if needed
        self.load(args.load_epoch)

    # ---- Core API ---- #

    def zero_grad(self):
        self.G.zero_grad(set_to_none=True)

    def step(self):
        self.G.step()

    def schedule(self, metric=None):
        if self.scheduler is None:
            return
        if self.scheduler_type == "plateau":
            if metric is not None:
                self.scheduler.step(metric)
        else:
            self.scheduler.step()

    def get_lr(self):
        return self.G.param_groups[0]["lr"]

    # ---- Saving / Loading ---- #

    def _path(self, epoch):
        return os.path.join(self.save_dir, f"optim-{epoch}.pt")

    def save(self, epoch):
        torch.save({
            "optimizer": self.G.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None
        }, self._path(epoch))

    def load(self, epoch):
        if epoch <= 0:
            return

        path = self._path(epoch)
        if not os.path.exists(path):
            return

        print(f"Loading optimizer: {path}")
        state = torch.load(path, map_location=self.args.device)
        self.G.load_state_dict(state["optimizer"])

        if self.scheduler and state.get("scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
