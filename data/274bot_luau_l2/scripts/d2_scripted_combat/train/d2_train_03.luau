manifest {
    apiVersion = 2,
    name = "Hill Giants Rapid Ranged",
    version = "1.0.0",
    author = "carol",
    description = "Kills Hill Giants (id 117) on rapid ranged mode while monitoring worn arrow count.",
    category = "Combat",
    tags = { "ranged", "giants", "combat" },
    settings = {
        ammo = { type = "string", default = "Rune arrow", label = "Ammo Name" },
        min_ammo = { type = "number", default = 25, min = 1, max = 500, label = "Min Arrows" },
    },
    capabilities = {},
}

local HILL_GIANT_ID = 117

return {
    tick = function(api: Api)
        local ammoName = api.settings.str("ammo", "Rune arrow")
        local minAmmo = math.floor(api.settings.num("min_ammo", 25))
        if api.equipment.count(ammoName) < minAmmo then
            api.stop("Low on " .. ammoName)
        end
        local res = api.combat.fight({
            target = { npcId = HILL_GIANT_ID },
            pick = "nearest",
            notTargetingOthers = true,
            style = "ranged",
            rangedMode = "rapid",
            food = true,
            potions = true,
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Hill Giant:", res.value.report["end"], "ticks:", res.value.report.ticks)
        end
        api.wait()
    end,
}
