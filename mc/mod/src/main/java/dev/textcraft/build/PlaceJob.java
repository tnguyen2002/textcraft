package dev.textcraft.build;

import net.minecraft.block.BlockState;
import net.minecraft.block.entity.BlockEntity;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.Clearable;
import net.minecraft.util.math.BlockPos;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;

/**
 * A list of block changes applied a slice per tick. While placing it records what it replaced (state and
 * block-entity data), so the change can be undone with {@link #undoJob()}.
 */
public class PlaceJob {
    /** Notify clients, but no neighbour updates or shape updates: states are placed exactly as given. */
    private static final int FLAGS = 2 | 16;

    public record Op(BlockPos pos, BlockState state, NbtCompound nbt) {}

    public final ServerWorld world;
    public final UUID player;
    public final String label;
    private final List<Op> ops;
    private final boolean record;
    private final List<Op> replaced = new ArrayList<>();
    private final Set<BlockPos> seen = new HashSet<>();
    private int next = 0;
    /** True while more ops may still arrive (a streamed build); the job is done only once it is closed. */
    private boolean open = false;

    public PlaceJob(ServerWorld world, UUID player, String label, List<Op> ops, boolean record) {
        this.world = world;
        this.player = player;
        this.label = label;
        this.ops = ops;
        this.record = record;
    }

    public boolean done() {
        return !open && next >= ops.size();
    }

    /** Keep the job alive while ops are still streaming in. */
    public void setOpen(boolean open) {
        this.open = open;
    }

    public void add(Op op) {
        ops.add(op);
    }

    public int total() {
        return ops.size();
    }

    public int progress() {
        return next;
    }

    /** Apply up to `budget` changes; returns how many it used. */
    public int step(int budget) {
        int used = 0;
        while (used < budget && next < ops.size()) {
            Op op = ops.get(next++);
            used++;
            if (!world.isInBuildLimit(op.pos())) continue;
            BlockState old = world.getBlockState(op.pos());
            BlockEntity oldBe = world.getBlockEntity(op.pos());
            if (old == op.state() && op.nbt() == null) continue;
            if (record && seen.add(op.pos())) {
                replaced.add(new Op(op.pos(), old, oldBe == null ? null : oldBe.createNbtWithIdentifyingData()));
            }
            if (oldBe != null) Clearable.clear(oldBe); // no item drops from replaced containers
            world.setBlockState(op.pos(), op.state(), FLAGS);
            if (op.nbt() != null) {
                BlockEntity be = world.getBlockEntity(op.pos());
                if (be != null) {
                    be.readNbt(op.nbt());
                    be.markDirty();
                }
            }
        }
        return used;
    }

    /** A job that puts back everything this job has changed so far (newest first). */
    public PlaceJob undoJob() {
        List<Op> back = new ArrayList<>(replaced);
        java.util.Collections.reverse(back);
        return new PlaceJob(world, player, "undo " + label, back, false);
    }
}
