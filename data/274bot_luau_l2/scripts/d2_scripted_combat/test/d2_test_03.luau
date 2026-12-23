manifest {
    apiVersion = 2,
    name = "Metal Dragons Fire Wave",
    version = "1.0.0",
    author = "carol",
    description = "Casts Fire Wave with Fire Blast fallback on Iron and Steel dragons across two boxes with Shark banking.",
    category = "Combat",
    tags = { "magic", "dragons", "slayer", "banking" },
    settings = {
        min_sharks = { type = "number", default = 3, min = 1, max = 16, label = "Restock Below" },
    },
    capabilities = {},
}

local METAL_ZONES = {
    { min_x = 2714, min_z = 9432, max_x = 2736, max_z = 9454, level = 0 },
    { min_x = 2737, min_z = 9440, max_x = 2755, max_z = 9464, level = 0 },
}

return {
    tick = function(api: Api)
        local minSharks = math.floor(api.settings.num("min_sharks", 3))
        if api.inventory.count("Shark") < minSharks then
            if api.bank.openNearest().status == "done" then
                api.bank.withdraw("Shark", "Withdraw-10")
                api.bank.close()
            end
        end
        local res = api.combat.fight({
            target = { npc = { "Iron dragon", "Steel dragon" } },
            pick = "lowestHealth",
            area = METAL_ZONES,
            style = "magic",
            spells = { "Fire Wave", "Fire Blast" },
            fallbackSpells = true,
            prayer = true,
            potions = true,
            food = true,
            budgetTicks = 220,
        })
        if res.kind == "done" and res.value and res.value.report then
            local r = res.value.report
            api.log("Metal dragon:", r["end"], "casts:", r.casts, "antifire:", r.antifireDoses)
        end
        api.wait()
    end,
}
