manifest {
    apiVersion = 2,
    name = "Karamja Lesser Demons Neural",
    version = "1.0.0",
    author = "alice",
    description = "Greedy PvE neural combat loop for Lesser Demons with corpse filtering.",
    category = "Combat",
    tags = { "pve", "neural-combat", "demons" },
    settings = {
        policy = { type = "string", default = "pve", label = "Policy" },
        flee_hp = { type = "number", default = 25, min = 5, max = 90, label = "Flee HP %" },
    },
    capabilities = {},
}

local kills = 0

local function findAliveDemon(api: Api)
    for _, npc in ipairs(api.npcs({ name = "Lesser demon", radius = 15 })) do
        if npc.maxHp == 0 or npc.hp > 0 then
            return npc
        end
    end
    return nil
end

return {
    tick = function(api: Api)
        if not api.status.inGame() then return end
        local demon = findAliveDemon(api)
        if demon == nil then
            api.wait()
            return
        end
        local res = api.combat.neural({
            policy = api.settings.str("policy", "pve"),
            stochastic = false,
            stopOnNpcDead = demon.id,
            maxTicks = 180,
            fleeHpPct = math.floor(api.settings.num("flee_hp", 25)),
            emergencyHp = 18,
        })
        if res.outcome == "target_npc_dead" then
            kills += 1
            api.log("Demon slain, total kills:", kills)
        elseif res.outcome == "flee" or res.outcome == "failed" then
            api.stop("Stopped on " .. tostring(res.reason or res.error or res.outcome))
        end
        api.wait()
    end,
}
