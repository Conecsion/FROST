from FROST.utils.distributed import (
    init_distributed,
    is_main_process,
    all_reduce_mean,
)
from FROST.utils.checkpoint import save_ds_checkpoint

def main():
    init_distributed()

    loss = compute_loss()
    loss = all_reduce_mean(loss)

    if is_main_process():
        print("loss:", loss.item())



for step in range(start_step, max_step):
    loss = engine(...)
    engine.backward(loss)
    engine.step()

    if step % save_every == 0:
        save_ds_checkpoint(engine, "ckpts/model_a", tag=f"step{step}")

