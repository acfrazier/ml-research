manifest {
    apiVersion = 2,
    name = "Giant Mole Neural Tracker",
    version = "1.0.0",
    author = "bob",
    description = "Falador Mole Lair neural bossing with custom RLG2 checkpoint, rope exit retries, and HUD.",
    category = "Combat",
    tags = { "boss", "mole", "neural-combat" },
    settings = {
        policy = { type = "string", default = "models/giant_mole_rlg2.rlg", label = "Policy" },
    },
    capabilities = {},
}

local MOLE_ID = 3340
local LAIR_CENTER = { x = 1761, z = 5186, level = 0 }
local EXIT_ROPE = { x = 1752, z = 5237, level = 0 }
local FALADOR_TELE = 1170
local PROTECT_MELEE = 5623
local tracker = { kills = 0, mode = "Staging" }

local function exitLair(api: Api)
    api.interface.button(FALADOR_TELE)
    api.wait()
    for _ = 1, 4 do
        api.loc.interact(EXIT_ROPE, "Climb")
        api.wait()
    end
    api.interface.button(PROTECT_MELEE)
end

return {
    tick = function(api: Api)
        tracker.mode = "Walking to center"
        api.walk.near(LAIR_CENTER.x, LAIR_CENTER.z, LAIR_CENTER.level, 3, { allowDangerZones = true })
        tracker.mode = "Fighting Mole"
        local res = api.combat.neural({
            policy = api.settings.str("policy", "models/giant_mole_rlg2.rlg"),
            stochastic = false,
            stopOnNpcDead = MOLE_ID,
            maxTicks = 240,
            fleeHpPct = 26,
            fleeOutOfPrayer = true,
            emergencyHp = 20,
        })
        if res.outcome == "target_npc_dead" then
            tracker.kills += 1
            api.log("Giant Mole killed:", tracker.kills)
        elseif res.outcome == "flee" then
            tracker.mode = "Escaping"
            exitLair(api)
            api.stop("Escaped Mole Lair: " .. tostring(res.reason))
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(24, 18, 10, 0.76)"
        ctx:fillRect(10, 10, 210, 50)
        ctx.fillStyle = "#f0d8a8"
        ctx.font = "12px sans-serif"
        ctx:fillText("Giant Mole  kills: " .. tracker.kills, 18, 28)
        ctx:fillText("Mode: " .. tracker.mode, 18, 46)
    end,
}
