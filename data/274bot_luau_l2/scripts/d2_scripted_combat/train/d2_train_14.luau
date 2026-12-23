manifest {
    apiVersion = 2,
    name = "Taverley Blue Dragons Ranged",
    version = "1.0.0",
    author = "bob",
    description = "Safespots Blue Dragons across two dungeon boxes, loots Dragon bones, and banks when full.",
    category = "Combat",
    tags = { "ranged", "dragons", "looting", "banking" },
    settings = {
        min_arrows = { type = "number", default = 40, min = 1, max = 500, label = "Min Arrows" },
    },
    capabilities = {},
}

local DRAGON_BOXES = {
    { min_x = 2892, min_z = 9792, max_x = 2914, max_z = 9812, level = 0 },
    { min_x = 2915, min_z = 9788, max_x = 2932, max_z = 9808, level = 0 },
}
local bonesLooted = 0

return {
    tick = function(api: Api)
        local minArrows = math.floor(api.settings.num("min_arrows", 40))
        if api.equipment.count("Rune arrow") < minArrows then
            api.stop("Out of Rune arrows")
        end
        if api.inventory.free() <= 2 then
            if api.bank.openNearest().status == "done" then
                api.bank.deposit("Dragon bones")
                api.bank.close()
            end
        end
        local res = api.combat.fight({
            target = { npc = "Blue dragon" },
            pick = "lowestHealth",
            notTargetingOthers = true,
            area = DRAGON_BOXES,
            style = "ranged",
            rangedMode = "rapid",
            potions = true,
            food = true,
            prayer = false,
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Blue dragon:", res.value.report["end"], "ticks:", res.value.report.ticks)
        end
        for _, g in ipairs(api.ground({ name = "Dragon bones", radius = 10 })) do
            if api.inventory.free() > 0 then
                api.interact.obj(g.tile.x, g.tile.z, g.tile.level, "Take", g.id)
                bonesLooted += 1
                break
            end
        end
        api.wait()
    end,
}
