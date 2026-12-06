package dev.textcraft.build;

import net.minecraft.Bootstrap;
import net.minecraft.SharedConstants;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.block.StairsBlock;
import net.minecraft.state.property.Properties;
import net.minecraft.util.BlockRotation;
import net.minecraft.util.math.Direction;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** Every blockstate string the model produced in the eval builds (palette.txt) parses into the exact state. */
class ParseStateTest {
    @BeforeAll
    static void boot() {
        SharedConstants.createGameVersion();
        Bootstrap.initialize();
    }

    @Test
    void allEvalPaletteStringsParse() throws IOException {
        List<String> bad = new ArrayList<>();
        int n = 0;
        try (InputStream in = getClass().getResourceAsStream("/palette.txt")) {
            for (String s : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
                if (s.isBlank()) continue;
                n++;
                BlockState st = TextcraftBuild.parseState(s);
                if (st == null) { bad.add(s + " -> unknown block"); continue; }
                int br = s.indexOf('[');
                if (br < 0) continue;
                for (String kv : s.substring(br + 1, s.length() - 1).split(",")) {
                    String[] p = kv.split("=", 2);
                    var prop = st.getBlock().getStateManager().getProperty(p[0]);
                    if (prop == null || !st.get(prop).toString().equals(p[1])) {
                        // Comparable#toString differs from the serialized name for enums; compare names
                        String got = prop == null ? "missing" : nameOf(st, prop);
                        if (!p[1].equals(got)) bad.add(s + " -> " + p[0] + "=" + got);
                    }
                }
            }
        }
        System.out.println("parsed " + n + " palette strings, " + bad.size() + " problems");
        bad.stream().limit(40).forEach(System.out::println);
        assertTrue(bad.isEmpty(), bad.size() + " problems, e.g. " + bad.stream().limit(5).toList());
    }

    @Test
    void redstonePartsAreRecognised() {
        for (String s : List.of("redstone_wire", "lever[face=floor,powered=true]", "redstone_torch", "redstone_block",
                "repeater[facing=north,delay=2]", "comparator", "observer[facing=up]", "piston[facing=up]",
                "sticky_piston", "redstone_lamp", "dispenser", "dropper", "hopper", "oak_door", "iron_trapdoor")) {
            assertTrue(PlaceJob.isRedstone(TextcraftBuild.parseState(s)), s);
        }
        for (String s : List.of("stone", "oak_planks", "tnt", "sand", "water", "torch", "glass_pane")) {
            assertFalse(PlaceJob.isRedstone(TextcraftBuild.parseState(s)), s);
        }
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static String nameOf(BlockState st, net.minecraft.state.property.Property prop) {
        return prop.name(st.get(prop));
    }

    @Test
    void rotationTurnsFacing() {
        BlockState s = TextcraftBuild.parseState("oak_stairs[facing=east,half=top]");
        assertEquals(Blocks.OAK_STAIRS, s.getBlock());
        assertEquals(Direction.EAST, s.get(StairsBlock.FACING));
        assertEquals(Direction.SOUTH, s.rotate(BlockRotation.CLOCKWISE_90).get(StairsBlock.FACING));
        assertEquals(Direction.WEST, s.rotate(BlockRotation.CLOCKWISE_180).get(StairsBlock.FACING));
        BlockState log = TextcraftBuild.parseState("spruce_log[axis=x]");
        assertEquals(Direction.Axis.Z, log.rotate(BlockRotation.CLOCKWISE_90).get(Properties.AXIS));
        assertNull(TextcraftBuild.parseState("not_a_block"));
    }
}
