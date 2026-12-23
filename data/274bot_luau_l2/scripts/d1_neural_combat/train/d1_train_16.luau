manifest {
    apiVersion = 2,
    name = "Jungle Demon Multi-Ripcord",
    version = "1.0.0",
    author = "bob",
    description = "Dispatches distinct escape handlers for out_of_food, out_of_prayer, and emergency_hp ripcords.",
    category = "Combat",
    tags = { "quest", "boss", "neural-combat" },
    settings = {
        policy = { type = "string", default = "pve", label = "Policy" },
        max_ticks = { type = "number", default = 300, min = 120, max = 500, label = "Max Ticks" },
    },
    capabilities = {},
}

local JUNGLE_DEMON_ID = 1472
local CAMELOT_TELE = 1174
local LUMBRIDGE_TELE = 1167
local EXIT_PORTAL = { x = 2715, z = 9180, level = 1 }
local state = { stage = "Engaging", reason = "none" }

local function handleRipcord(api: Api, reason: string?)
    state.reason = reason or "unknown"
    if reason == "out_of_food" then
        api.interface.button(CAMELOT_TELE)
        api.wait()
    elseif reason == "out_of_prayer" and api.inventory.count("Ring of dueling(8)") > 0 then
        api.interact.heldByName("Ring of dueling(8)", "Rub")
        for _ = 1, 4 do api.wait(); api.dialog.answer(1) end
    else
        api.interface.button(LUMBRIDGE_TELE)
        api.wait()
        for _ = 1, 3 do api.loc.interact(EXIT_PORTAL, "Enter"); api.wait() end
    end
    api.interface.button(5621)
end

return {
    tick = function(api: Api)
        local res = api.combat.neural({
            policy = api.settings.str("policy", "pve"),
            stochastic = false,
            stopOnNpcDead = JUNGLE_DEMON_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 300)),
            fleeHpPct = 22,
            fleeOutOfPrayer = true,
            emergencyHp = 19,
            lockEquipSwitches = false,
        })
        if res.outcome == "flee" then
            state.stage = "Ripcord"
            handleRipcord(api, res.reason)
            api.stop("Jungle Demon ripcord: " .. state.reason)
        elseif res.outcome == "target_npc_dead" then
            state.stage = "Victory"
            api.stop("Jungle Demon defeated!")
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(10, 24, 14, 0.78)"
        ctx:fillRect(10, 10, 220, 48)
        ctx.fillStyle = "#b8ff9e"
        ctx.font = "12px sans-serif"
        ctx:fillText("Jungle Demon: " .. state.stage, 18, 28)
        ctx:fillText("Ripcord: " .. state.reason, 18, 46)
    end,
    onStop = function(reason: string)
        api.log("Jungle Demon stop:", reason)
    end,
}
