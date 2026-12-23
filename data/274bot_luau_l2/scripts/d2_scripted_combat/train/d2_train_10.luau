manifest {
    apiVersion = 2,
    name = "Ankou Crumble Undead",
    version = "1.0.0",
    author = "bob",
    description = "Magic slayer script casting Crumble Undead on Ankous and Skeletons and picking up valuable drops.",
    category = "Combat",
    tags = { "magic", "undead", "looting" },
    settings = {
        loot_radius = { type = "number", default = 8, min = 1, max = 15, label = "Loot Radius" },
    },
    capabilities = {},
}

local LOOT_NAMES = { "Dragon bones", "Coins" }

local function pickLoot(api: Api)
    if api.inventory.free() <= 0 then return end
    local r = math.floor(api.settings.num("loot_radius", 8))
    for _, want in ipairs(LOOT_NAMES) do
        local found = api.ground({ name = want, radius = r })
        if #found > 0 then
            local g = found[1]
            api.interact.obj(g.tile.x, g.tile.z, g.tile.level, "Take", g.id)
            return
        end
    end
end

return {
    tick = function(api: Api)
        local res = api.combat.fight({
            target = { npc = { "Ankou", "Skeleton" } },
            pick = "nearest",
            notTargetingOthers = true,
            style = "magic",
            spells = { "Crumble Undead", "Earth Blast" },
            fallbackSpells = true,
            prayer = true,
            food = true,
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Undead fight:", res.value.report["end"], "casts:", res.value.report.casts)
        end
        pickLoot(api)
        api.wait()
    end,
}
