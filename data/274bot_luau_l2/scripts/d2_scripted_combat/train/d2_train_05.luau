manifest {
    apiVersion = 2,
    name = "Aggressive NPC Retaliator",
    version = "1.0.0",
    author = "alice",
    description = "Audits worn equipment and retaliates against any attacking NPC in controlled melee mode.",
    category = "Combat",
    tags = { "melee", "retaliate", "defence" },
    settings = {
        use_potions = { type = "boolean", default = true, label = "Drink Boost Potions" },
    },
    capabilities = {},
}

local loggedKit = false

return {
    tick = function(api: Api)
        if not loggedKit then
            local worn = api.equipment.items()
            api.log("Starting with worn items:", #worn)
            loggedKit = true
        end
        local nearby = api.npcs({ radius = 10 })
        local res = api.combat.fight({
            target = { attackers = "npcs" },
            style = "melee",
            meleeMode = "controlled",
            retaliate = true,
            food = true,
            potions = api.settings.bool("use_potions", true),
            prayer = false,
            budgetTicks = 110,
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Retaliation:", res.value.report["end"], "nearby npcs:", #nearby)
        end
        api.wait()
    end,
}
