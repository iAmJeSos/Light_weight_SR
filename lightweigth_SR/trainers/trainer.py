# trainer.py
import torch
from tqdm import tqdm
from contextlib import nullcontext

class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        optimizer,
        criterion,
        device,
        scaler=None,
        use_amp=False,
        grad_clip=None,
        grad_accum_steps=1
    ):

        self.model = model
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scaler = scaler
        self.use_amp = use_amp
        self.grad_clip = grad_clip
        self.grad_accum_steps = max(1, int(grad_accum_steps))

    def train_epoch(self):

        self.model.train()

        total_loss = 0

        pbar = tqdm(self.train_loader)

        autocast_ctx = torch.amp.autocast("cuda") if self.use_amp else nullcontext()

        self.optimizer.zero_grad(set_to_none=True)

        for step, (lr, hr) in enumerate(pbar):

            lr = lr.to(self.device, non_blocking=True)
            hr = hr.to(self.device, non_blocking=True)

            with autocast_ctx:

                sr = self.model(lr)

                # divide so accumulated gradient matches a single large-batch step
                loss = self.criterion(sr, hr) / self.grad_accum_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            is_step = ((step + 1) % self.grad_accum_steps == 0) \
                or (step + 1 == len(self.train_loader))

            if is_step:
                if self.scaler is not None:
                    if self.grad_clip is not None:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)

            # report the un-scaled per-micro-batch loss
            loss_value = loss.item() * self.grad_accum_steps
            total_loss += loss_value
            pbar.set_description(f"Loss: {loss_value:.4f}")

        return total_loss / len(self.train_loader)