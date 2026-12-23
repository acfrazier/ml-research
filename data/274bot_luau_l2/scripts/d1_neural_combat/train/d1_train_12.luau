manifest {
    apiVersion = 2,
    name = "Elvarg Neural Dragon Slayer",
    version = "1.0.0",
    author = "bob",
    description = "Elvarg boss fight with locked shield switches, Falador tele ripcord, and gate fallback.",
    category = "Combat",
    tags = { "quest", "boss", "dragon", "neural-combat" },
    settings = {
        min_def = { type = "number", default = 40, min = 1, max = 99, label = "Min Defence" },
        emergency_hp = { type = "number", default = 16, min = 5, max = 60, label = "Emergency HP" },
    },
    capabilities = {},
}

local ELVARG_ID = 742
local FALADOR_TELE = 1170
local WALL_TILE = { x = 2846, z = 9636, level = 0 }
local summary = { status = "Verifying stats", outcome = "pending" }

local function verifyStats(api: Api)
    local def = api.stat("defence")
    local hp = api.stat("hitpoints")
    local minDef = math.floor(api.settings.num("min_def", 40))
    if def and def.base < minDef then
        api.stop("Defence below threshold: " .. def.base)
    end
    if hp and hp.base < 35 then
        api.stop("Hitpoints too low for Elvarg")
    end
end

return {
    tick = function(api: Api)
        verifyStats(api)
        summary.status = "Fighting Elvarg"
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = ELVARG_ID,
            maxTicks = 260,
            fleeHpPct = 20,
            emergencyHp = math.floor(api.settings.num("emergency_hp", 16)),
            lockEquipSwitches = true,
        })
        summary.outcome = res.outcome
        if res.outcome == "flee" then
            summary.status = "Escaping lair"
            api.interface.button(FALADOR_TELE)
            api.wait()
            for _ = 1, 4 do
                api.loc.interact(WALL_TILE, "Climb-over")
                api.wait()
            end
            api.stop("Escaped Elvarg: " .. tostring(res.reason))
        elseif res.outcome == "target_npc_dead" then
            summary.status = "Elvarg slain"
            api.stop("Elvarg defeated in " .. res.ticks .. " ticks")
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 12, 24, 0.75)"
        ctx:fillRect(10, 10, 224, 52)
        ctx.fillStyle = "#f4d06f"
        ctx.font = "12px sans-serif"
        ctx:fillText("Elvarg: " .. summary.status, 18, 28)
        ctx:fillText("Last: " .. summary.outcome, 18, 48)
    end,
    onStop = function(reason: string)
        api.log("Elvarg script ended:", reason, "outcome:", summary.outcome)
    end,
}
