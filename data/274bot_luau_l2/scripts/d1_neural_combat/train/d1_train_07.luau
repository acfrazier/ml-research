manifest {
    apiVersion = 2,
    name = "Barrows Dharok Neural",
    version = "1.0.0",
    author = "alice",
    description = "Dharok crypt neural handler with strict prayer ripcord and stair climb escape.",
    category = "Combat",
    tags = { "barrows", "pve", "neural-combat" },
    settings = {
        policy = { type = "string", default = "policies/barrows_dharok_rlg3.rlg", label = "Policy Path" },
        emergency_hp = { type = "number", default = 24, min = 10, max = 60, label = "Emergency HP" },
    },
    capabilities = {},
}

local DHAROK_ID = 2026
local STAIRS_TILE = { x = 3558, z = 9703, level = 3 }
local PROTECT_MELEE = 5623
local phase = "Checking Prayer"

local function climbStairsOut(api: Api)
    for _ = 1, 4 do
        api.loc.interact(STAIRS_TILE, "Climb-up")
        api.wait()
    end
end

return {
    tick = function(api: Api)
        local pray = api.stat("prayer")
        if pray and pray.level < 15 then
            api.stop("Prayer too low to face Dharok safely")
        end
        phase = "Engaging Dharok"
        local res = api.combat.neural({
            policy = api.settings.str("policy", "policies/barrows_dharok_rlg3.rlg"),
            stochastic = false,
            stopOnNpcDead = DHAROK_ID,
            maxTicks = 200,
            fleeHpPct = 35,
            fleeOutOfPrayer = true,
            emergencyHp = math.floor(api.settings.num("emergency_hp", 24)),
        })
        if res.outcome == "flee" then
            phase = "Climbing out"
            climbStairsOut(api)
            api.interface.button(PROTECT_MELEE)
            api.stop("Exited Dharok crypt: " .. tostring(res.reason))
        elseif res.outcome == "target_npc_dead" then
            phase = "Crypt clear"
            api.log("Dharok defeated in", res.ticks, "ticks")
            api.stop("Dharok down")
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(25, 10, 10, 0.78)"
        ctx:fillRect(8, 8, 210, 44)
        ctx.fillStyle = "#ffdd99"
        ctx.font = "12px sans-serif"
        ctx:fillText("Barrows Dharok: " .. phase, 16, 34)
    end,
}
