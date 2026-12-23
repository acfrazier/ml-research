manifest {
    apiVersion = 2,
    name = "Dagannoth Rex Neural Anchor",
    version = "1.1.0",
    author = "dave",
    description = "Stages at Dagannoth Rex safe tile with triple ripcords, duel-ring escape, and ladder fallback.",
    category = "Combat",
    tags = { "boss", "dagannoth", "neural-combat" },
    settings = {
        max_ticks = { type = "number", default = 240, min = 80, max = 450, label = "Max Ticks" },
    },
    capabilities = {},
}

local REX_ID = 2883
local ANCHOR = { x = 2923, z = 4442, level = 0 }
local LADDER = { x = 2900, z = 4449, level = 0 }
local hud = { kills = 0, state = "Staging" }

local function escapeChamber(api: Api)
    if api.inventory.count("Ring of dueling(8)") > 0 then
        api.interact.heldByName("Ring of dueling(8)", "Rub")
        for _ = 1, 4 do
            api.wait()
            api.dialog.answer(1)
        end
    else
        for _ = 1, 4 do
            api.loc.interact(LADDER, "Climb-up")
            api.wait()
        end
    end
    api.interface.button(5621)
end

return {
    tick = function(api: Api)
        hud.state = "Moving to anchor"
        api.walk.to(ANCHOR.x, ANCHOR.z, ANCHOR.level, { allowDangerZones = true })
        for _, npc in ipairs(api.npcs({ id = REX_ID, radius = 15 })) do
            if npc.maxHp > 0 and npc.hp <= 0 then
                hud.state = "Waiting for despawn"
                api.wait()
                return
            end
        end
        hud.state = "Fighting Rex"
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = REX_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 240)),
            fleeHpPct = 25,
            fleeOutOfPrayer = true,
            emergencyHp = 22,
        })
        if res.outcome == "target_npc_dead" then
            hud.kills += 1
            api.log("Rex down! Total:", hud.kills)
        elseif res.outcome == "flee" then
            hud.state = "Escaping (" .. tostring(res.reason) .. ")"
            escapeChamber(api)
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(0, 20, 28, 0.72)"
        ctx:fillRect(10, 10, 215, 50)
        ctx.fillStyle = "#88f0d8"
        ctx.font = "12px sans-serif"
        ctx:fillText("Dagannoth Rex  kills: " .. hud.kills, 18, 28)
        ctx:fillText("State: " .. hud.state, 18, 46)
    end,
}
