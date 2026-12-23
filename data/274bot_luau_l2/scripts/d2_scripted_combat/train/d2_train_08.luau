manifest {
    apiVersion = 2,
    name = "Slayer Cave Multi-Box",
    version = "1.0.0",
    author = "dave",
    description = "Hunts across two distinct slayer cave AreaBoxes with random target selection.",
    category = "Combat",
    tags = { "slayer", "melee", "area" },
    settings = {
        use_potions = { type = "boolean", default = true, label = "Use Potions" },
    },
    capabilities = {},
}

local ZONES = {
    { min_x = 2790, min_z = 9990, max_x = 2810, max_z = 10012, level = 0 },
    { min_x = 2815, min_z = 9995, max_x = 2835, max_z = 10020, level = 0 },
}
local stats = { kills = 0, swings = 0 }

return {
    tick = function(api: Api)
        local out = api.combat.fight({
            target = { npc = { "Rockslug", "Desert Lizard", "Hill Giant" } },
            pick = "random",
            notTargetingOthers = true,
            area = ZONES,
            radius = 14,
            lostRadius = 22,
            style = "melee",
            meleeMode = "aggressive",
            food = true,
            potions = api.settings.bool("use_potions", true),
        })
        if out.kind == "done" and out.value and out.value.report then
            local r = out.value.report
            stats.swings += r.swings
            if r["end"] == "killed" then stats.kills += 1 end
            api.log("Slayer box fight:", r["end"], "kills:", stats.kills)
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(0, 0, 0, 0.7)"
        ctx:fillRect(10, 10, 200, 48)
        ctx.fillStyle = "#c8f4ff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Cave kills: " .. stats.kills, 18, 28)
        ctx:fillText("Total swings: " .. stats.swings, 18, 46)
    end,
}
