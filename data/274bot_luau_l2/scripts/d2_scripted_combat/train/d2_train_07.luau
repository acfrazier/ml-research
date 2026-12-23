manifest {
    apiVersion = 2,
    name = "Named Player Duelist",
    version = "1.0.0",
    author = "carol",
    description = "Equips Rune scimitar and engages a specific player target with accurate melee PvP combat.",
    category = "Combat",
    tags = { "pvp", "melee", "duel" },
    settings = {
        opponent = { type = "string", default = "bob", label = "Target Player" },
    },
    capabilities = {},
}

local rounds = 0
local lastEnd = "idle"

return {
    tick = function(api: Api)
        if api.equipment.count("Rune scimitar") == 0 and api.inventory.count("Rune scimitar") > 0 then
            api.equipment.wear("Rune scimitar")
        end
        local foe = api.settings.str("opponent", "bob")
        local res = api.combat.fight({
            target = { player = foe },
            style = "melee",
            meleeMode = "accurate",
            pvp = true,
            prayer = true,
            food = true,
            potions = true,
            retaliate = false,
            budgetTicks = 160,
        })
        rounds += 1
        if res.kind == "done" and res.value and res.value.report then
            lastEnd = res.value.report["end"]
            api.log("Duel vs", foe, "result:", lastEnd)
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(16, 16, 28, 0.76)"
        ctx:fillRect(10, 10, 210, 50)
        ctx.fillStyle = "#ffcccc"
        ctx.font = "12px sans-serif"
        ctx:fillText("Duel rounds: " .. rounds, 18, 28)
        ctx:fillText("Last result: " .. lastEnd, 18, 46)
    end,
}
