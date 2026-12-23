manifest {
    apiVersion = 2,
    name = "Al-Kharid Palace Warriors",
    version = "1.0.0",
    author = "alice",
    description = "Trains controlled melee on Al-Kharid warriors inside the palace courtyard.",
    category = "Combat",
    tags = { "melee", "training", "al-kharid" },
    settings = {
        budget = { type = "number", default = 100, min = 30, max = 300, label = "Budget Ticks" },
    },
    capabilities = {},
}

local COURTYARD = { min_x = 3282, min_z = 3168, max_x = 3304, max_z = 3178, level = 0 }
local kills = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then return end
        local res = api.combat.fight({
            target = { npc = "Al-Kharid warrior" },
            pick = "nearest",
            notTargetingOthers = true,
            area = COURTYARD,
            style = "melee",
            meleeMode = "controlled",
            food = true,
            retaliate = true,
            budgetTicks = math.floor(api.settings.num("budget", 100)),
        })
        if res.kind == "done" and res.value and res.value.report then
            if res.value.report["end"] == "killed" then kills += 1 end
            api.log("Warrior:", res.value.report["end"], "kills:", kills)
        end
        api.wait()
    end,
}
