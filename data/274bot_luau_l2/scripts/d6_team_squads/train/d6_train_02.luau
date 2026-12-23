--!nonstrict
manifest {
    apiVersion = 2,
    name = "Squad Leader Handoff",
    version = "1.0.0",
    author = "274bot",
    description = "Audits active squad members, latches a team phase as leader, and rotates leadership.",
    category = "Team",
    tags = { "team", "leader", "rotation" },
    settings = {
        phaseName = {
            type = "string",
            default = "staging",
            label = "Phase label",
        },
    },
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }

return {
    tick = function(api: Api)
        local seat = api.team.join(ROSTER)
        if not seat then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("not in a team")
        end

        local active = 0
        for _, m in ipairs(st.members) do
            if m.state == "active" then
                active += 1
            end
        end

        api.log(
            "squad size=" .. tostring(st.size),
            "active=" .. tostring(active),
            "leader=" .. tostring(st.leader),
            "isLeader=" .. tostring(st.isLeader)
        )

        if st.isLeader then
            local phase = api.settings.str("phaseName", "staging")
            api.team.signal("phase", phase, { scope = "team", latch = true })
            api.wait()
            api.team.lead()
            api.wait()
        end

        api.stop("leader handoff complete")
    end,

    onStop = function(reason: string)
        api.team.leave()
        api.log("handoff ended:", reason)
    end,
}
