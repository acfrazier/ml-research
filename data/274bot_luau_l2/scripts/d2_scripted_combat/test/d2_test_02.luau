manifest {
    apiVersion = 2,
    name = "Ardougne Cage Ogres Ranged",
    version = "1.0.0",
    author = "bob",
    description = "Safespots caged Ogres by NPC IDs on rapid ranged mode and loots Coins.",
    category = "Combat",
    tags = { "ranged", "ogres", "safespot" },
    settings = {
        min_arrows = { type = "number", default = 30, min = 1, max = 500, label = "Min Arrows" },
    },
    capabilities = {},
}

local OGRE_IDS = { 115, 116 }
local count = 0

return {
    tick = function(api: Api)
        local minArrows = math.floor(api.settings.num("min_arrows", 30))
        if api.equipment.count("Rune arrow") < minArrows then
            api.stop("Low arrows at Ogre cage")
        end
        local res = api.combat.fight({
            target = { npcId = OGRE_IDS },
            pick = "random",
            radius = 10,
            lostRadius = 15,
            style = "ranged",
            rangedMode = "rapid",
            potions = true,
            food = false,
        })
        if res.kind == "done" and res.value and res.value.report then
            if res.value.report["end"] == "killed" then count += 1 end
            api.log("Ogre:", res.value.report["end"], "total:", count)
        end
        local coins = api.ground({ name = "Coins", radius = 6 })
        if #coins > 0 then
            local c = coins[1]
            api.interact.obj(c.tile.x, c.tile.z, c.tile.level, "Take", c.id)
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 26, 12, 0.78)"
        ctx:fillRect(10, 10, 210, 44)
        ctx.fillStyle = "#e4ffaa"
        ctx.font = "12px sans-serif"
        ctx:fillText("Caged Ogres slain: " .. count, 18, 36)
    end,
}
