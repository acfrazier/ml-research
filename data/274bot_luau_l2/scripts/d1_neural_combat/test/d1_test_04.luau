manifest {
    apiVersion = 2,
    name = "TzTok-Jad Final Wave Neural",
    version = "1.0.0",
    author = "dave",
    description = "Fight Caves TzTok-Jad neural prayer-flicker with locked ranged weapon, ripcords, and full telemetry.",
    category = "Combat",
    tags = { "boss", "fight-caves", "jad", "neural-combat" },
    settings = {
        checkpoint = { type = "string", default = "checkpoints/jad_prayer_rlg3.rlg", label = "Jad Checkpoint" },
        max_ticks = { type = "number", default = 450, min = 200, max = 900, label = "Max Ticks" },
    },
    capabilities = {},
}

local JAD_ID = 2745
local CAVE_EXIT = { x = 2413, z = 5117, level = 0 }
local CAMELOT_TELE = 1174
local hud = { phase = "Pre-flight", ticks = 0 }

local function dropAllOverheads(api: Api)
    api.interface.button(5621)
    api.interface.button(5622)
    api.interface.button(5623)
end

return {
    tick = function(api: Api)
        local ranged = api.stat("ranged")
        local prayer = api.stat("prayer")
        if (ranged and ranged.base < 70) or (prayer and prayer.base < 43) then
            api.stop("Need 70 Ranged and 43 Prayer for TzTok-Jad")
        end
        hud.phase = "Fighting TzTok-Jad"
        local res = api.combat.neural({
            policy = api.settings.str("checkpoint", "checkpoints/jad_prayer_rlg3.rlg"),
            stochastic = false,
            stopOnNpcDead = JAD_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 450)),
            fleeHpPct = 15,
            fleeOutOfPrayer = true,
            emergencyHp = 14,
            lockEquipSwitches = true,
        })
        hud.ticks += res.ticks
        if res.outcome == "target_npc_dead" then
            hud.phase = "Fire Cape Earned"
            dropAllOverheads(api)
            api.stop("TzTok-Jad defeated in " .. res.ticks .. " ticks!")
        elseif res.outcome == "flee" then
            hud.phase = "Emergency Exit"
            api.interface.button(CAMELOT_TELE)
            api.wait()
            for _ = 1, 3 do
                api.loc.interact(CAVE_EXIT, "Exit")
                api.wait()
            end
            dropAllOverheads(api)
            api.stop("Aborted Jad wave: " .. tostring(res.reason))
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(38, 12, 6, 0.80)"
        ctx:fillRect(10, 10, 232, 54)
        ctx.fillStyle = "#ff9944"
        ctx.font = "12px sans-serif"
        ctx:fillText("TzTok-Jad: " .. hud.phase, 18, 28)
        ctx:fillText("Combat ticks: " .. hud.ticks, 18, 48)
    end,
    onStop = function(reason: string)
        api.log("Jad run stopped:", reason, "ticks:", hud.ticks)
    end,
}
