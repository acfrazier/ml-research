manifest {
    apiVersion = 2,
    name = "Abyssal Demons Neural Tower",
    version = "1.0.0",
    author = "alice",
    description = "Custom RLG Abyssal Demon trainer with prayer drain verification and gradient paint bar.",
    category = "Combat",
    tags = { "slayer", "pve", "neural-combat" },
    settings = {
        checkpoint = { type = "string", default = "models/slayer_abyssal_v3.rlg", label = "Policy Checkpoint" },
        max_ticks = { type = "number", default = 260, min = 80, max = 500, label = "Max Ticks" },
    },
    capabilities = {},
}

local ABYSSAL_ID = 1615
local PROTECT_MELEE = 5623
local CAMELOT_TELE = 1174
local kills = 0
local statusText = "Idle"

local function safeDropMeleePrayer(api: Api)
    local p = api.stat("prayer")
    if not p or p.level <= 0 then return end
    local startLevel = p.level
    api.interface.button(PROTECT_MELEE)
    for _ = 1, 4 do api.wait() end
    local now = api.stat("prayer")
    if now and now.level < startLevel then
        api.interface.button(PROTECT_MELEE)
    end
end

return {
    tick = function(api: Api)
        local pray = api.stat("prayer")
        if pray and pray.base < 43 then
            api.stop("Requires 43 Prayer for Protect from Melee")
        end
        statusText = "Slaying Abyssal Demon"
        local res = api.combat.neural({
            policy = api.settings.str("checkpoint", "models/slayer_abyssal_v3.rlg"),
            stochastic = false,
            stopOnNpcDead = ABYSSAL_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 260)),
            fleeHpPct = 24,
            fleeOutOfPrayer = true,
            emergencyHp = 20,
        })
        if res.outcome == "target_npc_dead" then
            kills += 1
            statusText = "Loot window"
            api.log("Abyssal Demon slain, total:", kills)
        elseif res.outcome == "flee" then
            statusText = "Escaping (" .. tostring(res.reason) .. ")"
            api.interface.button(CAMELOT_TELE)
            api.wait()
            safeDropMeleePrayer(api)
            api.stop("Left Slayer Tower: " .. tostring(res.reason))
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        local grad = ctx:createLinearGradient(8, 8, 228, 8)
        grad:addColorStop(0, "rgba(32, 12, 48, 0.85)")
        grad:addColorStop(1, "rgba(72, 18, 54, 0.85)")
        ctx.fillStyle = grad
        ctx:fillRect(8, 8, 220, 48)
        ctx.fillStyle = "#ffffff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Abyssal Neural  kills: " .. kills, 16, 26)
        ctx:fillText(statusText, 16, 44)
    end,
}
