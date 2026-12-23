manifest {
    apiVersion = 2,
    name = "Hill Giants Duel-Ring Escaper",
    version = "1.2.0",
    author = "carol",
    description = "Neural PvE Hill Giants with Ring of dueling dialog-polled ripcord escape and HUD.",
    category = "Combat",
    tags = { "pve", "neural-combat", "giants" },
    settings = {
        flee_pct = { type = "number", default = 30, min = 10, max = 80, label = "Flee HP %" },
        flee_prayer = { type = "boolean", default = true, label = "Flee Out of Prayer" },
    },
    capabilities = {},
}

local RINGS = {
    "Ring of dueling(8)", "Ring of dueling(7)", "Ring of dueling(6)", "Ring of dueling(5)",
    "Ring of dueling(4)", "Ring of dueling(3)", "Ring of dueling(2)", "Ring of dueling(1)",
}
local state = { status = "Scanning", kills = 0, lastOutcome = "-" }

local function rubDuelRing(api: Api): boolean
    for _, name in ipairs(RINGS) do
        if api.inventory.count(name) > 0 then
            api.interact.heldByName(name, "Rub")
            for _ = 1, 5 do api.wait(); api.dialog.answer(1) end
            return true
        end
    end
    return false
end

return {
    tick = function(api: Api)
        local target = nil
        for _, npc in ipairs(api.npcs({ name = "Hill Giant", radius = 15 })) do
            if npc.maxHp == 0 or npc.hp > 0 then target = npc; break end
        end
        if target == nil then
            state.status = "Waiting for spawn"
            api.wait()
            return
        end
        state.status = "Fighting Hill Giant"
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = target.id,
            maxTicks = 150,
            fleeHpPct = math.floor(api.settings.num("flee_pct", 30)),
            fleeOutOfPrayer = api.settings.bool("flee_prayer", true),
            emergencyHp = 16,
        })
        state.lastOutcome = res.outcome
        if res.outcome == "target_npc_dead" then
            state.kills += 1
        elseif res.outcome == "flee" then
            state.status = "Escaping via Duel Ring"
            rubDuelRing(api)
            api.interface.button(5623)
            api.log("Fled Hill Giants:", res.reason)
            api.stop("Fled safely: " .. tostring(res.reason))
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(12, 16, 24, 0.72)"
        ctx:fillRect(10, 10, 220, 56)
        ctx.fillStyle = "#e8f0ff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Hill Giants Neural  kills: " .. state.kills, 18, 28)
        ctx:fillText(state.status .. " (" .. state.lastOutcome .. ")", 18, 48)
    end,
}
